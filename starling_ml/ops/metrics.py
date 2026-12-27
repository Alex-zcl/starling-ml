"""Чистые функции накопления confusion-статистик и метрик."""

import torch
from .tensors import class_indices


def multilabel_stats(logits, target, threshold=0.5, valid_mask=None, ignore_index=-100, *, per_image=False):
    """Считает TP/FP/FN/TN по классам для независимых sigmoid-каналов."""
    if logits.shape != target.shape:
        raise ValueError("Для multilabel формы логитов и меток должны совпадать")
    prediction = torch.sigmoid(logits) >= threshold
    from .reduction import element_map

    valid = (target != ignore_index) & element_map(valid_mask, logits).bool()
    if target.ndim == 1:
        prediction, target, valid = prediction[:, None], target[:, None], valid[:, None]
    target = target.bool()
    if per_image and target.ndim == 2:
        prediction, target, valid = (x.unsqueeze(-1) for x in (prediction, target, valid))
    dims = tuple(range(2, target.ndim))
    if not per_image:
        dims = (0, *dims)

    tp = ((prediction & target) & valid).sum(dims).float()
    fp = ((prediction & ~target) & valid).sum(dims).float()
    fn = ((~prediction & target) & valid).sum(dims).float()
    tn = ((~prediction & ~target) & valid).sum(dims).float()
    return tp, fp, fn, tn


def multiclass_stats(logits, target, num_classes, valid_mask=None, ignore_index=-100, *, per_image=False):
    """Строит confusion matrix и переводит её в one-vs-rest статистики."""
    prediction = logits.argmax(dim=1).reshape(-1)
    if target.ndim == logits.ndim:
        target = target.squeeze(1)
    if logits.shape[1] != num_classes or target.shape != logits[:, 0].shape:
        raise ValueError("Проверьте размер батча, пространственные оси и число классов")
    safe, valid = class_indices(target, num_classes, ignore_index, valid_mask)
    target = safe[valid]
    prediction = prediction[valid.reshape(-1)]

    # Сдвиг индексов даёт отдельную матрицу для каждого изображения за один bincount.
    offset = 0
    groups = 1
    if per_image:
        groups = logits.shape[0]
        ids = torch.arange(groups, device=logits.device).view(groups, *([1] * (valid.ndim - 1)))
        offset = ids.expand_as(valid)[valid] * num_classes**2
    confusion = (
        torch.bincount(
            offset + target * num_classes + prediction,
            minlength=groups * num_classes**2,
        )
        .reshape(groups, num_classes, num_classes)
        .float()
    )
    if not per_image:
        confusion = confusion[0]
    tp = confusion.diagonal(dim1=-2, dim2=-1)
    fp = confusion.sum(-2) - tp
    fn = confusion.sum(-1) - tp
    tn = confusion.sum((-2, -1)).unsqueeze(-1) - tp - fp - fn
    return tp, fp, fn, tn


def metrics_from_stats(tp, fp, fn, tn, eps=1e-7):
    """Вычисляет интерпретируемые метрики из накопленных статистик."""
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "dice": dice,
        "iou": iou,
        "accuracy": accuracy,
    }
