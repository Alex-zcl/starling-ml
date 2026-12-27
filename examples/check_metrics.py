"""Сравнение с единым батчем локально и под torchrun на двух CPU."""
from contextlib import nullcontext
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from starling_ml import get_config, launch
from starling_ml.distributed import distributed_session, gather
from starling_ml.modules.control.weights import MetricAdaptiveWeights
from starling_ml.modules.detection import DetectionMetrics
from starling_ml.modules.metrics.detection import SegmentationDetectionMetrics
from starling_ml.modules.metrics.objective import ObjectiveMetric
from starling_ml.modules.metrics.segmentation import SegmentationMetrics
from starling_ml.ops.losses import overlap_objective
from starling_ml.ops.objectives import MixedObjective
from starling_ml.ops.pointwise import binary_objective, categorical_loss_objective


def objectives(logits, ids):
    target = torch.tensor([[[1, 0]], [[0, 0]], [[-100, -100]], [[1, 1]], [[0, 1]]])[ids]
    binary = target.expand(-1, 2, -1)
    weights = dict(sample_weight=ids.double() + 1, element_weight=ids[:, None] + torch.tensor([1, 2]))
    bce = binary_objective(logits, binary, class_weight=[1., 3.], **weights)
    ce = categorical_loss_objective(logits, target[:, 0], label_cost=[3., 1.], **weights)
    focal = binary_objective(logits, binary, gamma=2, reduction="element_mean", **weights)
    dice = overlap_objective(logits, binary, aggregation="batch", empty_target="false_positive",
                             return_objective=True, **weights)
    iou = overlap_objective(logits, binary, kind="iou", aggregation="sample",
                            empty_target="ignore", return_objective=True, **weights)
    mix = MixedObjective(((logits.new_tensor(0.3), ce), (logits.new_tensor(0.7), dice)))
    return bce, ce, focal, dice, iou, mix


def update(index, ids, distributed):
    torch.manual_seed(21)
    raw = torch.nn.Linear(4, 4, bias=False).double()
    model = DistributedDataParallel(raw) if distributed else raw
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.arange(20).reshape(5, 4).double() / 20
    output = model(x[ids]).reshape(-1, 2, 2)
    loss = objectives(output, ids)[index].value(distributed=distributed)
    loss.backward()
    optimizer.step()
    return loss.detach(), raw.weight.grad, raw.weight.detach()


def check_tied_scores(rank, world):
    target = dict(labels=torch.tensor([0]), boxes=torch.tensor([[0., 0., 1., 1.]]))
    empty = {k: v[:0] for k, v in target.items()}
    pred = dict(target, scores=torch.tensor([0.8]))
    ctx = {}
    metric = DetectionMetrics(ctx)
    metric.setup("pred", "truth", 1)
    metric._emit = lambda *a, **k: None
    for truth in ([empty, empty, target], [target]):
        metric.reaction("validation_start")
        ctx["truth"] = truth[rank::world]
        ctx["pred"] = [pred] * len(ctx["truth"])
        if ctx["truth"]:
            metric()
        metric.reaction("validation_end")
        torch.testing.assert_close(ctx["metrics.validation.map"], 1 / len(truth))


def check_phase(ids, size):
    ctx = {}
    loss = ObjectiveMetric(ctx)
    loss.setup()
    pixel = SegmentationMetrics(ctx)
    pixel.setup(2, image_iou="by_image")
    detection = SegmentationDetectionMetrics(ctx)
    detection.setup(2, [1, 1])
    adaptive = MetricAdaptiveWeights(ctx)
    adaptive.setup(2)
    for module in (pixel, detection, adaptive):
        module._emit = lambda *a, **k: None
    # Один и тот же набор, в том числе изображение с пустой маской.
    logits = torch.arange(20, dtype=torch.double).reshape(5, 2, 2) - 6
    target = (torch.arange(20).reshape(5, 2, 2) % 3 == 0)
    target[1] = False
    for start in range(0, len(ids), 2):
        part = ids[start:start + 2]
        ctx["validation.loss"] = objectives(logits[part], part)[-1].tensor()
        ctx["model.logits"], ctx["batch.mask"] = logits[part], target[part]
        loss()
        pixel()
        detection()
    for module in (loss, pixel, detection):
        module.reaction("validation_end")
    adaptive.reaction("metrics_ready", phase="validation", prefix="metrics.validation")
    expected = objectives(logits[:size], torch.arange(size))[-1].value()
    torch.testing.assert_close(ctx["metrics.validation.loss"], expected.item())

    # Эталонные счётчики до деления, без вызова распределённых модулей.
    pred, truth = logits[:size] >= 0, target[:size]
    tp = (pred & truth).sum(2)
    union = (pred | truth).sum(2)
    torch.testing.assert_close(ctx["metrics.validation.iou"], tp.sum(0) / union.sum(0).clamp_min(1))
    mean = (tp / union.clamp_min(1)).sum(0) / (union > 0).sum(0).clamp_min(1)
    torch.testing.assert_close(ctx["by_image"], mean)
    detected = tp / truth.sum(2).clamp_min(1) > 0.75
    false_alarm = ~truth.any(2) & pred.any(2)
    precision = detected.sum(0) / (detected | false_alarm).sum(0).clamp_min(1)
    recall = detected.sum(0) / truth.any(2).sum(0).clamp_min(1)
    torch.testing.assert_close(ctx["detection.validation.precision"], precision)
    torch.testing.assert_close(ctx["detection.validation.recall"], recall)
    for key in ("weights.positive", "weights.negative", "weights.class"):
        for copy in gather(ctx[key]):
            torch.testing.assert_close(ctx[key], copy)


if __name__ == "__main__":
    distributed = "WORLD_SIZE" in os.environ
    with distributed_session("gloo") if distributed else nullcontext(0) as rank:
        world = dist.get_world_size() if distributed else 1
        check_tied_scores(rank, world)
        ids = torch.arange(5)
        for index in range(6):
            expected = update(index, ids, False)
            actual = update(index, ids[rank::world], distributed)
            torch.testing.assert_close(actual, expected)
        for size in (5, 1):
            check_phase(ids[:size][rank::world], size)
            cfg = get_config("segmentation_validation", max_steps=2)
            cfg["modules"]["validation_dataset"]["params"]["kwargs"]["size"] = size
            cfg["modules"]["validation_batch"]["params"]["batch_size"] = 2
            data = launch(cfg).context.data
            assert data["run.validation_index"] == 2
            values = gather(torch.tensor(data["metrics.validation.loss"]))
            torch.testing.assert_close(values[0], values[-1])
        for task in ("detection", "instance_segmentation"):
            assert launch(get_config(task, max_steps=2)).context.data["run.step"] == 2
        print("PASS: objectives, gradients, weights, uneven validation and detection")
