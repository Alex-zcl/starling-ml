"""Ошибки 0.4.0, воспроизведённые на небольших входах из аудита."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from starling_ml import Engine, Module, analyze_config, get_config, read_config
from starling_ml.core.context import Context
from starling_ml.modules.data.loader import DataLoaderSource
from starling_ml.ops.losses import overlap_from_probabilities
from starling_ml.ops.pointwise import categorical_loss_objective
from starling_ml.ops.reduction import categorical_objective


class Trace(Module):
    def setup(self):
        self.events = []

    def reaction(self, signal, source=None, **payload):
        self.events.append(signal)


class RegressionTests(unittest.TestCase):
    def test_bad_class_returns_report(self):
        cfg = {"modules": {"a": {"class": 12}}, "contracts": {"a": {}}}
        self.assertFalse(analyze_config(cfg).ok)

    def test_invalid_steps(self):
        for step in [
            {"loop": {"count": -1, "body": []}},
            {"when": {"condition": True, "equals": 1, "not_equals": 2, "body": []}},
            {"signal": {"name": "x", "payload": {"source": 1}}},
        ]:
            self.assertFalse(analyze_config({"pipeline": [step]}).ok)

    def test_batch_outputs_checked_before_setup(self):
        cfg = get_config("classification")
        cfg["modules"]["batch"]["params"]["outputs"]["typo"] = "target"
        self.assertFalse(analyze_config(cfg).ok)

    def test_yaml_duplicate_keys(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("constants:\n  seed: 1\n  seed: 2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed"):
                read_config(path)

    def test_frozen_kwargs(self):
        cfg = get_config("diffusion", max_steps=1)
        params = cfg["modules"]["forward"]["params"]
        cfg["constants"]["inputs"] = params["inputs"]
        params["inputs"] = "$const:inputs"
        self.assertEqual(Engine(cfg).run().context.data["run.step"], 1)

    def test_cyclic_validation_source(self):
        cfg = get_config("segmentation_validation")
        cfg["modules"]["validation_batch"]["params"]["cycle"] = True
        self.assertFalse(analyze_config(cfg).ok)

    def test_missing_validation_block(self):
        cfg = get_config("classification")
        cfg["modules"]["phase"]["params"]["validate_every"] = 1
        self.assertFalse(analyze_config(cfg).ok)

    @unittest.expectedFailure
    def test_run_end_follows_step(self):
        cfg = get_config("classification", max_steps=1)
        cfg["modules"]["trace"] = {"class": __name__ + ".Trace"}
        cfg["contracts"]["trace"] = {}
        events = Engine(cfg).run().modules["trace"].events
        self.assertLess(events.index("run_step_end"), events.index("run_end"))
        self.assertEqual(events[0], "run_started")
        self.assertEqual(events[-1], "run_end")

    @unittest.expectedFailure
    def test_invalid_batch_keeps_previous_pair(self):
        ctx = Context({}, {"data": {"creates": ["x", "y"]}})
        data = DataLoaderSource(ctx.view("data"))
        data.setup([(1, 2), (3,)], ["x", "y"])
        data()
        with self.assertRaises(ValueError):
            data()
        self.assertEqual(dict(ctx.data), {"x": 1, "y": 2})

    @unittest.expectedFailure
    def test_early_checkpoint_rejected(self):
        cfg = get_config("classification")
        cfg["modules"]["save"] = {
            "class": "starling_ml.modules.monitoring.checkpoint.Checkpoint",
            "params": {"path": "unused.pt", "signal": "optimizer_step"},
        }
        cfg["contracts"]["save"] = {"reads": ["run.step"]}
        self.assertFalse(analyze_config(cfg).ok)

    @unittest.expectedFailure
    def test_no_accidental_outer_product(self):
        with self.assertRaises(ValueError):
            categorical_objective(
                torch.tensor([1.0, 9.0]), torch.tensor([True, True]), sample_weight=[[1.0], [0.0]]
            )

    @unittest.expectedFailure
    def test_negative_batch_weight(self):
        with self.assertRaises(ValueError):
            overlap_from_probabilities(
                torch.tensor([[0.9], [0.8]]),
                torch.tensor([[1.0], [0.0]]),
                aggregation="batch",
                sample_weight=[1.0, -0.5],
            )

    @unittest.expectedFailure
    def test_focal_gradient_at_saturation(self):
        x = torch.tensor([[30.0, -30.0]], requires_grad=True)
        categorical_loss_objective(x, torch.tensor([0]), gamma=0.5).value().backward()
        self.assertTrue(x.grad.isfinite().all())

    @unittest.expectedFailure
    def test_independent_teacher_params(self):
        cfg = get_config("distillation")
        cfg["modules"]["model"]["params"]["kwargs"]["hidden"] = 8
        self.assertNotIn("hidden", cfg["modules"]["teacher"]["params"]["kwargs"])

    @unittest.expectedFailure
    def test_seed_controls_sampler(self):
        cfg = get_config("classification")
        cfg["constants"]["seed"] = 91
        engine = Engine(cfg).setup()
        self.addCleanup(engine.close)
        self.assertEqual(engine.modules["batch"].generator.initial_seed(), 91)


class ValidationTests(unittest.TestCase):
    def test_self_reference_is_invalid_before_setup(self):
        cfg = get_config("classification")
        cfg["modules"]["model"]["params"]["kwargs"]["hidden"] = "$ctx:model.raw"
        self.assertIn("SETUP_SELF", {e.code for e in analyze_config(cfg).errors})
        with self.assertRaises(ValueError):
            Engine(cfg, check=False)

    def test_separate_mutation_and_replacement(self):
        contracts = {"a": {"creates": ["x"]}, "b": {"updates": ["x"]}, "c": {"mutates": ["x"]}}
        ctx = Context({}, contracts)
        a, b, c = map(ctx.view, contracts)
        with self.assertRaises(PermissionError):
            b["x"] = []
        a["x"] = []
        c.mutable("x").append(1)
        self.assertEqual(b["x"], [1])
        with self.assertRaises(PermissionError):
            b.mutable("x")
        with self.assertRaises(PermissionError):
            c["x"] = []
        contracts["b"]["updates"].clear()
        b["x"] = [2]
        self.assertEqual(a["x"], [2])

    def test_bounded_iterate(self):
        cfg = get_config("classification")
        cfg["pipeline"] = [{"iterate": {"source": "batch", "max_iterations": 2, "body": []}}]
        self.assertEqual(Engine(cfg).run().modules["batch"].cursor, 8)

    def test_dynamic_count(self):
        cfg = get_config("classification")
        cfg["pipeline"] = [{"loop": {"count": "$ctx:run.stop", "body": []}}]
        with self.assertRaisesRegex(ValueError, "целое"):
            Engine(cfg).run()

    def test_progress_guard(self):
        cfg = get_config("classification")
        cfg["pipeline"] = [
            {
                "while": {
                    "condition": True,
                    "progress": "$ctx:run.step",
                    "max_stalled": 2,
                    "body": [],
                }
            }
        ]
        with self.assertRaisesRegex(RuntimeError, "прогресса"):
            Engine(cfg).run()

    def test_default_forward_output(self):
        cfg = get_config("classification")
        del cfg["modules"]["forward"]["params"]["output"]
        cfg["contracts"]["forward"]["creates"] = ["other"]
        cfg["contracts"]["loss"]["reads"] = ["other", "batch.target"]
        cfg["modules"]["loss"]["params"]["prediction"] = "other"
        self.assertIn("OUTPUT_KEY", {e.code for e in analyze_config(cfg).errors})
