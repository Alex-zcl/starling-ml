"""Границы численных операций и значения, которые видит пользователь."""

import unittest

import torch

from starling_ml import Engine, analyze_config, get_config
from starling_ml.distributed import distributed_config
from starling_ml.modules.metrics.objective import ObjectiveMetric
from starling_ml.modules.optimization import OptimizationManager
from starling_ml.ops.detection import detection_ap, detection_objective
from starling_ml.ops.losses import generalized_dice_objective, overlap_objective
from starling_ml.ops.metrics import multiclass_stats
from starling_ml.ops.pointwise import binary_objective, categorical_loss_objective
from starling_ml.ops.statistics import DatasetStatistics


class NumericalTests(unittest.TestCase):
    def test_masked_nan_before_softmax(self):
        for loss in (categorical_loss_objective, overlap_objective, generalized_dice_objective):
            with self.subTest(loss=loss.__name__):
                x = torch.tensor([[0.5, 0.1], [float("nan"), 1.0]], requires_grad=True)
                y = torch.tensor([0, -100])
                if loss == categorical_loss_objective:
                    value = loss(x, y).value()
                elif loss == overlap_objective:
                    value = loss(x, y, activation="softmax", mode="multiclass")
                else:
                    value = loss(x, y)
                value.backward()
                self.assertTrue(torch.isfinite(value))
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue((x.grad[1] == 0).all())

    def test_fractional_gamma(self):
        for dtype in (torch.float32, torch.float64):
            x = torch.tensor([[300.0, -300.0]], dtype=dtype, requires_grad=True)
            categorical_loss_objective(x, torch.tensor([0]), gamma=0.5).value().backward()
            binary_objective(x, torch.tensor([[1.0, 0.0]]), gamma=0.5).value().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_invalid_shapes_and_weights(self):
        with self.assertRaises(ValueError):
            categorical_loss_objective(torch.zeros(1, 2), torch.tensor([0, 1]))
        for options in (
            {"sample_weight": [1.0, -0.5]},
            {"case_class_weight": [1.0, 1.0]},
            {"case_class_weight": [[1.0, 0.0], [1.0, torch.inf]]},
        ):
            with self.assertRaises(ValueError):
                generalized_dice_objective(torch.zeros(2, 2), torch.tensor([0, 1]), **options)

    def test_consistent_valid_labels(self):
        stats = DatasetStatistics(["a", "b"], mode="multiclass")
        stats.update([1, 255], "study1", valid_mask=[True, False])
        self.assertEqual(stats.positive.tolist(), [0, 1])
        with self.assertRaises(ValueError):
            multiclass_stats(torch.ones(1, 2), torch.tensor([0.8]), 2)
        with self.assertRaises(ValueError):
            multiclass_stats(torch.ones(1, 3), torch.tensor([1]), 2)

    def test_detection_counts(self):
        with self.assertRaises(ValueError):
            detection_objective([{}], [{}, {}])
        with self.assertRaises(ValueError):
            detection_ap([{}], [{}, {}], 2)
        record = {"labels": torch.tensor([0]), "boxes": torch.zeros(2, 4), "scores": torch.ones(1)}
        with self.assertRaises(ValueError):
            detection_ap([record], [record.copy()], 2)


class AggregationTests(unittest.TestCase):
    def test_validation_with_short_last_batch(self):
        def run(size):
            cfg = get_config("segmentation_validation", max_steps=2)
            cfg["modules"]["validation_batch"]["params"]["batch_size"] = size
            return Engine(cfg).run().context.data

        # Один большой батч и шесть по пять с остатком из двух дают один результат.
        small, large = run(5), run(32)
        self.assertAlmostEqual(
            small["metrics.validation.loss"], large["metrics.validation.loss"], places=6
        )
        self.assertNotAlmostEqual(
            small["metrics.validation.loss"], small["validation.loss"].item(), places=6
        )

    def test_external_loss_requires_denominator(self):
        ctx = {"validation.loss": torch.tensor(2.0)}
        metric = ObjectiveMetric(ctx)
        metric.setup()
        with self.assertRaisesRegex(ValueError, "normalizer"):
            metric()
        metric.setup(normalizer="count")
        ctx["count"] = 3
        metric()
        ctx.update({"count": 1, "validation.loss": torch.tensor(6.0)})
        metric()
        metric.reaction("validation_end")
        self.assertEqual(ctx["metrics.validation.loss"], 3.0)

    def test_no_support(self):
        value = categorical_loss_objective(torch.rand(2, 3), torch.tensor([-100, -100])).tensor()
        ctx = {"validation.loss": value}
        metric = ObjectiveMetric(ctx)
        metric.setup()
        metric()
        metric.reaction("validation_end")
        self.assertEqual(ctx["metrics.validation.loss"], 0.0)

    def test_step_loss_includes_both_microbatches(self):
        def run(size, count, mode):
            cfg = get_config("classification", max_steps=1)
            cfg["modules"]["batch"]["params"]["batch_size"] = size
            cfg["modules"]["optimizer"]["params"].update(accumulation=count, accumulation_mode=mode)
            return Engine(cfg).run().context.data

        expected = run(8, 1, "exact")["train.loss"].item()
        for mode in ("exact", "micro_mean"):
            ctx = run(4, 2, mode)
            self.assertAlmostEqual(ctx["optim.main.loss"].item(), expected, places=6)
            self.assertFalse(ctx["optim.main.loss"].requires_grad)
            self.assertNotAlmostEqual(ctx["train.loss"].item(), expected, places=6)

    def test_partial_window_at_pipeline_end(self):
        cfg = get_config("classification", max_steps=1)
        cfg["modules"]["optimizer"]["params"]["accumulation"] = 2
        cfg["pipeline"] = [cfg["pipeline"][0], *cfg["pipeline"][1]["while"]["body"]]
        with self.assertRaisesRegex(RuntimeError, "flush_optimization"):
            Engine(cfg).run()

    def test_parameter_groups(self):
        model = torch.nn.Linear(2, 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            OptimizationManager({}).setup(model, parameter_groups=[{"names": ["bias", "bias"]}])
        with self.assertWarnsRegex(UserWarning, "bias"):
            OptimizationManager({}).setup(model, parameter_groups=[{"names": ["weight"]}])

    def test_unsupported_combinations(self):
        cfg = get_config("gan")
        with self.assertRaisesRegex(ValueError, "GAN"):
            distributed_config(cfg)
        cfg["modules"]["optimizer"]["params"]["accumulation"] = 2
        self.assertFalse(analyze_config(cfg).ok)
        cfg = get_config("contrastive")
        cfg["modules"]["optimizer"]["params"]["accumulation"] = 2
        self.assertIn("LOCAL_NEGATIVES", str(analyze_config(cfg)))
