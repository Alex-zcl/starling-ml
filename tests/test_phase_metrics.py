import unittest

import torch

from starling_ml.modules.metrics.segmentation import SegmentationMetrics
from starling_ml.modules.metrics.objective import ObjectiveMetric
from starling_ml.ops.detection import detection_ap


class PhaseMetrics(unittest.TestCase):
    def test_equal_scores_are_one_threshold(self):
        target = dict(labels=torch.tensor([0]), boxes=torch.tensor([[0., 0., 1., 1.]]),
                      masks=torch.ones(1, 2, 2))
        empty = {k: v[:0] for k, v in target.items()}
        pred = dict(target, scores=torch.tensor([0.8]))
        for masks in (False, True):
            for truth in ([empty, empty, target], [empty, target, empty], [target, empty, empty]):
                result = detection_ap([pred] * 3, truth, 1, use_masks=masks)
                self.assertAlmostEqual(result["map"], 1 / 3)
            high = dict(pred, scores=torch.tensor([0.9]))
            result = detection_ap([high, pred, pred], [target, empty, target], 1, use_masks=masks)
            self.assertAlmostEqual(result["map"], (1 + 2 / 3) / 2)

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
