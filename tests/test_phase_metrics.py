import unittest

import torch

from starling_ml.modules.metrics.segmentation import SegmentationMetrics
from starling_ml.modules.metrics.objective import ObjectiveMetric


class PhaseMetrics(unittest.TestCase):
    def test_global_and_per_image_iou(self):
        # У трёх изображений объединение масок имеет площади 3, 2, 0.
        ctx = {"model.logits": torch.tensor([[[1, 1, 1]], [[1, -1, -1]], [[-1, -1, -1]]]),
               "batch.mask": torch.tensor([[[1, 1, 1]], [[1, 1, 0]], [[0, 0, 0]]])}
        metric = SegmentationMetrics(ctx)
        metric.setup(1, image_iou="by_image")
        metric._emit = lambda *a, **k: None
        metric()
        metric.reaction("validation_end")
        self.assertAlmostEqual(ctx["metrics.validation.iou"].item(), 4 / 5)
        self.assertAlmostEqual(ctx["by_image"].item(), (1 + 1 / 2) / 2)

    def test_empty_phase(self):
        metric = ObjectiveMetric({})
        metric.setup()
        with self.assertRaisesRegex(ValueError, "без единого батча"):
            metric.reaction("validation_end")
