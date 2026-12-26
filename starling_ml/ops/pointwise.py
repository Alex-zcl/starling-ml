"""BCE/focal/CE — чистая математика без Context."""

import torch
import torch.nn.functional as F
from .objectives import stable, positive_weight
from .reduction import pointwise_objective, categorical_objective, element_map
from .tensors import channel_view, class_indices


def _focal_factor(error_probability, gamma):
    # При p=1 и 0 < gamma < 1 производная степени в нуле бесконечна.
    # Исключаем ноль до pow, сохраняя нулевой вклад уверенного верного ответа.
    zero = error_probability == 0
    return error_probability.masked_fill(zero, 1).pow(gamma).masked_fill(zero, 0)


def binary_objective(
    logits,
    target,
    gamma=0.0,
    positive_cost=None,
    negative_cost=None,
    valid_mask=None,
    ignore_index=-100,
    **reduction,
):
    logits = stable(logits)
    if target.shape != logits.shape:
        raise ValueError("Binary target and logits must have identical shapes")
    valid = target != ignore_index
    if valid_mask is not None:
        valid = valid & element_map(valid_mask, logits).bool()
    logits = torch.where(valid, logits, torch.zeros_like(logits))
    target = torch.where(valid, target, torch.zeros_like(target)).to(logits.dtype)
    if not torch.isfinite(target).all() or ((target < 0) | (target > 1)).any() or gamma < 0:
        raise ValueError("Binary targets must be probabilities; gamma >= 0")
    pos = channel_view(
        positive_weight(1.0 if positive_cost is None else positive_cost, logits), logits
    )
    neg = channel_view(
        positive_weight(1.0 if negative_cost is None else negative_cost, logits), logits
    )
    # Компонентная формула корректна и для soft targets, без смешанных cross-terms.
    lp = F.softplus(-logits)
    ln = F.softplus(logits)
    if gamma:
        lp = lp * _focal_factor(torch.sigmoid(-logits), gamma)
        ln = ln * _focal_factor(torch.sigmoid(logits), gamma)
    loss = pos * target * lp + neg * (1 - target) * ln
    return pointwise_objective(loss, valid_mask=valid, **reduction)


def categorical_loss_objective(
    logits,
    target,
    gamma=0.0,
    label_cost=None,
    valid_mask=None,
    ignore_index=-100,
    label_smoothing=0.0,
    class_dim=1,
    **reduction,
):
    if logits.ndim < 2 or not -logits.ndim < class_dim < logits.ndim or class_dim == 0:
        raise ValueError("Выберите ось классов, отличную от оси батча")
    if target.ndim == logits.ndim:
        target = target.movedim(class_dim, 1)
    logits = stable(logits).movedim(class_dim, 1)
    if gamma < 0 or not 0 <= label_smoothing < 1:
        raise ValueError("Invalid focal gamma or label smoothing")
    classes = logits.shape[1]
    if target.shape == logits.shape:
        valid = element_map(valid_mask, logits[:, 0], channel=False).bool()
        soft = target.to(logits.dtype).masked_fill(~valid.unsqueeze(1), 0)
        if (soft < 0).any() or not torch.allclose(soft.sum(1), valid.to(logits.dtype), atol=1e-5):
            raise ValueError("Soft categorical targets must sum to one")
    else:
        if target.ndim == logits.ndim:
            target = target.squeeze(1)
        if target.shape != logits[:, 0].shape:
            raise ValueError("Формы logits и target не совпадают по батчу или пространству")
        safe, valid = class_indices(target, classes, ignore_index, valid_mask)
        soft = F.one_hot(safe, classes).movedim(-1, 1).to(logits.dtype)

    # Маскируем до log_softmax, чтобы исключённый NaN не попал в backward.
    logits = logits.masked_fill(~valid.unsqueeze(1), 0)
    soft = soft * (1 - label_smoothing) + label_smoothing / classes
    logp = F.log_softmax(logits, dim=1)
    base = -logp
    if gamma:
        base = base * _focal_factor(-logp.expm1(), gamma)
    if label_cost is not None:
        base = base * channel_view(positive_weight(label_cost, logits), logits)
    return categorical_objective((soft * base).sum(1), valid, **reduction)
