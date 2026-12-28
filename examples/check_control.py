"""Два запуска torchrun с тайм-аутом. Внешние логгеры заменены локально."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist

from starling_ml import Engine, Module, compose, get_config, get_experiment_config, launch, module_fragment
from starling_ml.checkpoint import load_checkpoint, read_checkpoint, save_rank_snapshot
from starling_ml.distributed import distributed_config, distributed_session, gather, is_main_process
from starling_ml.modules.optimization import OptimizationManager


class Trace(Module):
    def setup(self, local_stop=False, stop_on=None):
        self.events = []
        self.local_stop = local_stop
        self.stop_on = stop_on

    def reaction(self, signal, source=None, **data):
        self.events.append(signal)
        if signal == self.stop_on and is_main_process():
            self.signal("stop_requested", reason="boundary")
        if (self.local_stop and signal == "metrics_ready" and data["phase"] == "validation"
                and self.events.count("validation_end") == 2 and is_main_process()):
            self.signal("stop_requested", reason="local")


class Fail(Module):
    def __call__(self):
        if dist.get_rank() == 1:
            raise RuntimeError("intentional worker failure")


def check_stop(local):
    cfg = get_config("segmentation_validation", max_steps=6)
    cfg["modules"]["validation_dataset"]["params"]["kwargs"]["size"] = 1
    trace = module_fragment("trace", "__main__.Trace", {"local_stop": local})
    if not local:
        early = module_fragment(
            "early", "starling_ml.modules.control.training.EarlyStopping",
            dict(metric="metrics.validation.dice_mean", mode="max", min_delta=1., patience=1),
            {"reads": ["metrics.validation.dice_mean"]},
        )
        cfg = compose(cfg, early)
    engine = launch(compose(cfg, trace))
    events = engine.modules["trace"].events
    assert engine.context.data["run.step"] == events.count("step_finalized") == 2
    assert events.count("stop_requested") == 1 and events[-1] == "run_end"
    stop = events.index("stop_requested")
    assert events[stop - 1] == "metrics_ready" or events[stop - 1] == "weights_changed"
    assert "step_finalized" in events[stop:]


def check_boundary_stop():
    for event in ("step_finalized", "step_skipped"):
        cfg = get_config("classification", max_steps=4)
        cfg["pipeline"][-1]["while"]["max_stalled"] = 2
        trace = module_fragment("trace", "__main__.Trace", {"stop_on": event})
        if event == "step_skipped":
            cfg["modules"]["optimizer"]["params"]["fail_on_nonfinite"] = False
            cfg = compose(cfg, module_fragment("overflow", "__main__.Overflow",
                                              contract={"reads": ["model.raw"]}))
        engine = launch(compose(cfg, trace))
        events = engine.modules["trace"].events
        expected = 1 if event == "step_finalized" else 0
        assert engine.context.data["run.step"] == engine.context.data["optim.main.step"] == expected
        assert events.count(event) == events.count("stop_requested") == 1
        assert events[-1] == "run_end"


class Overflow(Module):
    def ready(self):
        if is_main_process():
            weight = next(self.context["model.raw"].parameters())
            weight.register_hook(lambda grad: grad * float("inf"))


def check_nonfinite(rank):
    # Неверный вход у одного участника должен остановить обоих до backward.
    for detached in (False, True):
        model = torch.nn.Linear(1, 1)
        ctx = {"count": 1}
        manager = OptimizationManager(ctx)
        manager.setup(model, normalizer="count")
        loss = model(torch.ones(1, 1)).sum()
        if rank == 0:
            loss = loss.detach() if detached else None
        ctx["train.loss"] = loss
        try:
            manager()
        except (ValueError, RuntimeError) as error:
            assert ("detached" if detached else "scalar tensor") in str(error)
        else:
            raise AssertionError("Все процессы должны отклонить неверный loss")

    for fail in (True, False):
        for value in (float("nan"), float("inf")):
            model = torch.nn.Linear(1, 1)
            ctx = {"count": 1}
            manager = OptimizationManager(ctx)
            manager._emit = lambda *a, **k: None
            manager.setup(model, normalizer="count", fail_on_nonfinite=fail)
            before = model.weight.detach().clone()
            ctx["train.loss"] = model(torch.ones(1, 1)).sum() + (0. if rank else value)
            try:
                manager()
            except FloatingPointError:
                assert fail
            else:
                assert not fail and ctx["optim.main.skipped"]
            assert ctx["optim.main.step"] == 0
            torch.testing.assert_close(before, model.weight)


def check_logging(directory):
    cfg = get_experiment_config("classification", max_steps=2,
                                monitoring=["tracking", "clearml"],
                                monitoring_options={"root": directory})
    save = module_fragment(
        "save", "starling_ml.modules.monitoring.checkpoint.Checkpoint",
        {"path": str(Path(directory) / "state-{rank}.pt")}, {"reads": ["run.step"]},
    )
    tb, clearml, progress = MagicMock(), MagicMock(), MagicMock()
    progress.tqdm.return_value.n = 0
    console = StringIO()
    with patch.dict(sys.modules, {"torch.utils.tensorboard": tb, "clearml": clearml,
                                  "tqdm.auto": progress}), redirect_stdout(console):
        launch(compose(cfg, save))
    writer = tb.SummaryWriter.return_value
    task = clearml.Task.init.return_value
    counts = torch.tensor([tb.SummaryWriter.call_count, writer.add_scalar.call_count,
                           writer.close.call_count, clearml.Task.init.call_count,
                           task.get_logger.return_value.report_scalar.call_count,
                           task.close.call_count, progress.tqdm.call_count,
                           progress.tqdm.return_value.close.call_count,
                           console.getvalue().count("step=")])
    totals = gather(counts)
    assert totals[0].tolist() == [1, 4, 1, 1, 4, 1, 1, 1, 3], totals
    assert all(not row.any() for row in totals[1:])
    path = Path(directory)
    assert len(list(path.glob("state-*.pt"))) == len(totals)
    if dist.is_initialized():
        state = read_checkpoint(path / f"state-{dist.get_rank()}.pt")["modules"]
        assert state["model"]["model.raw"] and not state["device"] and not state["ddp"]
        assert state["batch"]["rank"] == dist.get_rank()
    assert len((path / "experiment/experiment.log").read_text().splitlines()) == 3


def check_resume(directory, rank):
    for task in ("segmentation_validation", "diffusion"):
        cfg = get_config(task, max_steps=4)
        reference = launch(cfg).context.data
        state = launch(get_config(task, max_steps=2)).state_dict()
        if task == "segmentation_validation":
            # Воспроизводим старый формат завершённого курсора из 0.5.0.
            validation = state["validation_batch"]
            n = validation["dataset_length"]
            validation.pop("distributed")
            validation.update(order=list(range(n)), cursor=n, world=1, rank=0)
        path = str(Path(directory) / (task + "-{rank}.pt"))
        save_rank_snapshot(state, path)
        engine = Engine(distributed_config(cfg, "cpu"))
        resumed = load_checkpoint(engine, path.format(rank=rank)).run().context.data
        assert resumed["run.step"] == 4
        torch.testing.assert_close(resumed["model.raw"].state_dict(),
                                   reference["model.raw"].state_dict(), rtol=0, atol=0)
        key = "metrics.validation.loss" if task == "segmentation_validation" else "batch.noise_target"
        torch.testing.assert_close(resumed[key], reference[key], rtol=0, atol=0)


class Request(Module):
    def reaction(self, signal, source=None, **payload):
        if signal == "step_finalized" and payload["step"] == 2 and dist.get_rank() == 1:
            self.signal("checkpoint_requested")


def check_request(directory):
    root = Path(directory) / "checkpoints"
    cfg = compose(
        get_config("segmentation_validation", max_steps=4),
        module_fragment("request", "__main__.Request"),
        module_fragment("recovery", "starling_ml.modules.monitoring.checkpoint.CheckpointManager",
                        dict(directory=str(root), save_on_exit=False), {"reads": ["run.step"]}),
    )
    cfg["modules"]["validation_dataset"]["params"]["kwargs"]["size"] = 1
    full = launch(cfg)
    resumed = launch(resume=root / "last.json")
    torch.testing.assert_close(full.modules["model"].state_dict(),
                               resumed.modules["model"].state_dict(), rtol=0, atol=0)
    assert resumed.context.data["run.validation_index"] == 3


def run_workers(directory):
    for mode in ("normal", "failure"):
        result = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone",
             "--nproc-per-node=2", __file__, mode, directory],
            capture_output=True, timeout=90, text=True,
        )
        if mode == "failure":
            assert result.returncode and "intentional worker failure" in result.stderr, result.stderr
        else:
            assert result.returncode == 0, result.stderr
    print("PASS: early stop, local stop, NaN/Inf, single writer, per-rank files, worker failure")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with TemporaryDirectory() as root:
            run_workers(root)
    elif sys.argv[1] == "failure":
        cfg = compose(get_config("classification"), module_fragment("fail", "__main__.Fail"))
        cfg["pipeline"][-1]["while"]["body"].insert(1, {"call": "fail"})
        launch(cfg)
    else:
        with distributed_session("gloo") if "WORLD_SIZE" in os.environ else nullcontext(0) as rank:
            check_stop(False)
            check_stop(True)
            check_boundary_stop()
            check_nonfinite(rank)
            check_logging(sys.argv[2])
            if dist.is_initialized():
                check_resume(sys.argv[2], rank)
                check_request(sys.argv[2])
