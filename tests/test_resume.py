"""Снимок в середине того же плана обязан воспроизводить его оставшуюся часть."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from starling_ml import Engine, Module, compose, get_config, module_fragment
from starling_ml.checkpoint import load_checkpoint
from starling_ml.core.context import Context
from starling_ml.modules.data.general import BatchSource
from starling_ml.modules.processing.tensors import ResizeSegmentation


class History(Module):
    def setup(self):
        self.history = []

    def reaction(self, signal, source=None, **data):
        if signal == "metrics_ready":
            key = data["prefix"] + ".dice_mean"
            self.history.append((self.context["run.step"], key, self.context[key]))

    def state_dict(self):
        return list(self.history)

    def load_state_dict(self, state):
        self.history = list(state)


def experiment(path, steps=4, signal="step_finalized"):
    return compose(
        get_config("segmentation_validation", max_steps=steps),
        module_fragment(
            "save",
            "starling_ml.modules.monitoring.checkpoint.Checkpoint",
            {"path": str(path), "signal": signal},
            {"reads": ["run.step"]},
        ),
        module_fragment(
            "history",
            __name__ + ".History",
            contract={
                "reads": ["run.step", "metrics.train.dice_mean", "metrics.validation.dice_mean"]
            },
        ),
        module_fragment(
            "ramp",
            "starling_ml.modules.control.weights.LinearWeightSchedule",
            {
                "output": "weight",
                "start": 0.0,
                "target": 1.0,
                "steps": steps,
                "signal": "run_step_end",
            },
            {"reads": ["run.step"], "creates": ["weight"]},
        ),
    )


class ResumeTests(unittest.TestCase):
    def test_legacy_list_state(self):
        # У модуля 0.6 нет информации об областях и нет словаря верхнего уровня.
        with Engine(experiment("unused")) as engine:
            engine.setup()
            history = engine.modules["history"]
            history.history.append((3, "dice", 0.75))
            state = engine.state_dict()
            history.history.clear()
            engine.load_state_dict(state)
            self.assertEqual(history.history, [(3, "dice", 0.75)])

    def test_every_boundary_matches_full_run(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            full = Engine(experiment(root / "full-{step}.pt")).run()
            self.assertEqual(full.context.data["run.validation_index"], 3)
            for n in range(1, 5):
                with self.subTest(step=n):
                    cfg = experiment(root / "resumed-{step}.pt")
                    e = load_checkpoint(Engine(cfg), root / f"full-{n}.pt")
                    self.assertEqual(e.context.data["run.step"], n)
                    self.assertEqual(e.context.data["optim.main.step"], n)
                    self.assertEqual(e.context.data["weight"], n / 4)
                    e.run()
                    for name in ("history", "phase", "run"):
                        self.assertEqual(
                            e.modules[name].state_dict(), full.modules[name].state_dict()
                        )
                    for name in ("model", "optimizer", "batch"):
                        actual = e.modules[name].state_dict()
                        expected = full.modules[name].state_dict()
                        if name == "batch":
                            self.assertEqual(actual.pop("dataset_id"), expected.pop("dataset_id"))
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(e.context.data["run.validation_index"], 3)

    def test_extend_completed_run(self):
        # Продление сохраняет уже прошедшую финальную валидацию и не повторяет стартовую.
        with TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            Engine(experiment(path, steps=1, signal="run_end")).run()
            e = load_checkpoint(Engine(experiment(path, steps=2, signal="run_end")), path).run()
            self.assertEqual(e.context.data["run.validation_index"], 3)
            self.assertEqual(e.context.data["optim.main.step"], 2)

    def test_changed_batch_size(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            Engine(experiment(path, steps=1)).run()
            cfg = experiment(path)
            cfg["modules"]["batch"]["params"]["batch_size"] = 8
            e = Engine(cfg)
            with self.assertRaisesRegex(ValueError, "batch_size"):
                load_checkpoint(e, path)
            with self.assertRaises(RuntimeError):
                e.run()


class BatchTests(unittest.TestCase):
    def test_permission_error_preserves_cursor_and_data(self):
        ctx = Context({}, {"data": {"creates": ["a"]}})
        data = BatchSource(ctx.view("data"))
        data.setup([{"a": 1, "b": 2}], {"a": "a", "b": "b"})
        with self.assertRaises(PermissionError):
            data()
        self.assertEqual(dict(ctx.data), {})
        self.assertEqual(data.cursor, 0)

    def test_resize_class_masks(self):
        for size in [(4, 4), (4, 4, 4)]:
            view = Context({}, {"resize": {"creates": ["x", "y"]}}).view("resize")
            spatial = (8,) * len(size)
            view["x"] = torch.ones(2, 1, *spatial)
            view["y"] = torch.ones(2, *spatial, dtype=torch.long)
            resize = ResizeSegmentation(view)
            resize.setup("x", "y", size)
            resize()
            self.assertEqual(view["y"].shape, (2, *size))
            self.assertEqual(view["y"].dtype, torch.long)


class ScopeTests(unittest.TestCase):
    def test_scopes_and_owner(self):
        with Engine(experiment("unused")) as engine:
            engine.setup()
            state = engine.state_dict()
            self.assertTrue(state["model"])
            self.assertFalse(state["device"])
            self.assertEqual(engine.checkpoint_scopes(state)["history"], "local")
            engine.modules["model"].checkpoint_scope = {"model.raw": "shared"}
            self.assertEqual(engine.checkpoint_scopes(state)["model"]["model.raw"], "shared")
            engine.modules["history"].checkpoint_scope = {}
            with self.assertRaisesRegex(TypeError, "history"):
                engine.checkpoint_scopes(state)
            engine.modules["history"].checkpoint_scope = "global"
            with self.assertRaisesRegex(ValueError, "global"):
                engine.checkpoint_scopes(state)

    def test_detection_windows_are_local(self):
        from starling_ml.modules.metrics.detection import SegmentationDetectionMetrics

        for rank in range(2):
            metric = SegmentationDetectionMetrics({})
            metric.setup(1, [1])
            metric.tp += rank + 1
            metric.fp += 3
            metric.fn += 2
            state = metric.state_dict()
            metric.reset()
            metric.load_state_dict(state)
            self.assertEqual([metric.tp.item(), metric.fp.item(), metric.fn.item()], [rank+1, 3, 2])
