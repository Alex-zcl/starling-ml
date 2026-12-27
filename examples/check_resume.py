"""100 шагов против 40 + 60. Каждый отрезок выполняют новые процессы."""

import argparse
import os
from pathlib import Path
import random
import signal as signals
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from starling_ml import Module, compose, get_config, launch, module_fragment


def sample_rng():
    values = [random.random(), torch.rand(4)]
    if torch.cuda.is_available():
        values.append(torch.rand(4, device="cuda").cpu())
    try:
        import numpy as np
        values.append(float(np.random.rand()))
    except ImportError:
        pass
    return values


class Trace(Module):
    def setup(self):
        self.trace = dict(ids=[], steps=[], loss=[], dice=[], rng=[], events=[])

    def __call__(self):
        self.trace["ids"].extend(self.context["batch.ids"])
        # Реальное случайное преобразование меняет следующий градиент.
        x = self.context["batch.input"]
        self.context["batch.input"] = x + 0.01 * torch.randn_like(x)

    def reaction(self, signal, source=None, **data):
        if signal in ("validation_start", "validation_end", "weights_changed", "step_finalized"):
            self.trace["events"].append(signal)
        if signal == "metrics_ready" and data["phase"] == "validation":
            self.trace["dice"].append(self.context["metrics.validation.dice_mean"])
        if signal == "step_finalized":
            self.trace["steps"].append(data["step"])
            self.trace["loss"].append(float(self.context["optim.main.loss"]))
            self.trace["rng"].append(sample_rng())
            if (args.part == "stop" and data["step"] == args.cut
                    and int(os.environ.get("RANK", 0)) == 0):
                # Только первый участник получает запрос. План остаётся прежним.
                os.kill(os.getpid(), signals.SIGTERM)

    def state_dict(self):
        return self.trace

    def load_state_dict(self, state):
        self.trace = state


def experiment(root):
    cfg = get_config("segmentation_validation", max_steps=args.steps, seed=111)
    modules = cfg["modules"]
    modules["batch"]["params"]["outputs"]["batch.ids"] = "study_id"
    cfg["contracts"]["batch"]["creates"].append("batch.ids")
    modules["validation_dataset"]["params"]["kwargs"]["size"] = 1
    modules["phase"]["params"]["validate_every"] = 7
    if args.cuda:
        cfg["constants"]["device"] = "cuda"
        modules["optimizer"]["params"].update(amp=True, fail_on_nonfinite=False)
        modules["forward"]["params"]["autocast"] = True
    body = cfg["pipeline"][-1]["while"]["body"]
    body.insert(body.index({"call": "move_input"}) + 1, {"call": "trace"})
    return compose(
        cfg,
        module_fragment("trace", "__main__.Trace", contract={
            "reads": ["batch.ids", "optim.main.loss", "metrics.validation.dice_mean"],
            "updates": ["batch.input"],
        }),
        module_fragment("adaptive", "starling_ml.modules.control.weights.MetricAdaptiveWeights",
                        {"num_classes": 3}, {
                            "reads": ["metrics.validation.precision", "metrics.validation.recall"],
                            "creates": ["weights.positive", "weights.negative", "weights.class"],
                        }),
        module_fragment("recovery", "starling_ml.modules.monitoring.checkpoint.CheckpointManager",
                        dict(directory=str(root / "checkpoints"), save_on_exit=False),
                        {"reads": ["run.step"]}),
    )


def worker(root):
    rank = int(os.environ.get("RANK", 0))
    if args.part == "resume":
        engine = launch(resume=root / "last")
    else:
        engine = launch(experiment(root))
    if args.part == "stop":
        assert engine.context.data["run.step"] == args.cut
        return
    names = ("model", "optimizer", "phase", "run", "adaptive", "batch", "trace")
    state = {name: engine.modules[name].state_dict() for name in names}
    state["next"] = sample_rng()
    assert state["trace"]["steps"] == list(range(1, args.steps + 1))
    path = root / f"reference_{rank}.pt"
    if args.part == "full":
        torch.save(state, path)
        return
    expected = torch.load(path, weights_only=False, map_location="cpu")
    # Строки, структура фаз, индексы и случайность совпадают без допуска.
    for name in ("run", "phase"):
        assert expected.pop(name) == state.pop(name)
    for key in ("ids", "steps", "events"):
        assert expected["trace"].pop(key) == state["trace"].pop(key)
    for key in ("dataset_id", "order", "cursor", "epoch"):
        assert expected["batch"].pop(key) == state["batch"].pop(key)
    assert expected["optimizer"]["optimizer_step"] == state["optimizer"]["optimizer_step"]
    torch.testing.assert_close(expected.pop("next"), state.pop("next"), rtol=0, atol=0)
    torch.testing.assert_close(expected["trace"].pop("rng"), state["trace"].pop("rng"), rtol=0, atol=0)
    # На CPU сравниваем точно. Для CUDA допускаем округление float32.
    tol = dict(rtol=1e-5, atol=1e-6) if args.cuda else dict(rtol=0, atol=0)
    torch.testing.assert_close(expected, state, check_device=False, **tol)
    print(f"PASS rank={rank}: {args.steps} = {args.cut} + {args.steps - args.cut}")


def run():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if not args.cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    command = [sys.executable]
    if args.world > 1:
        command.extend(["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.world}"])
    with TemporaryDirectory() as folder:
        for part in ("full", "stop", "resume"):
            subprocess.run([*command, __file__, *sys.argv[1:], "--part", part, "--root", folder],
                           env=env, timeout=180, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--cut", type=int, default=40)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--part", choices=["full", "stop", "resume"])
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.part:
        worker(args.root)
    else:
        run()
