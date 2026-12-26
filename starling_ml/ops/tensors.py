"""Небольшие tensor-утилиты без зависимости от движка."""

import torch


def as_tensor(value, reference):
    """Переносит вес на устройство и dtype вычисляемого тензора."""
    if value is None:
        return None
    return torch.as_tensor(value, device=reference.device, dtype=reference.dtype)


def channel_view(values, tensor):
    """Преобразует [C] в форму, совместимую с [B, C, ...]."""
    values = as_tensor(values, tensor)
    if values is None or values.ndim == 0:
        return values
    if tensor.ndim == 1:
        if values.numel() != 1:
            raise ValueError("[B] output has one channel; use sample_weight for [B] weights")
        return values.reshape(())
    if values.ndim != 1 or values.numel() not in (1, tensor.shape[1]):
        raise ValueError("Channel weight must be scalar or contain C entries")
    return values.view(1, -1, *([1] * (tensor.ndim - 2)))


def _axis_weight(values, tensor, shape, name):
    from .objectives import positive_weight

    weight = positive_weight(values, tensor)
    if weight.ndim == 0:
        return weight
    if weight.shape != shape:
        raise ValueError(f"{name}: ожидалась форма {tuple(shape)}, получена {tuple(weight.shape)}")
    return weight.reshape(*shape, *([1] * (tensor.ndim - len(shape))))


def sample_view(values, tensor):
    """Вес [B] действует по оси примеров. Запрещаем случайное [B,1] * [B]."""
    return _axis_weight(values, tensor, tensor.shape[:1], "sample_weight")


def case_class_view(values, tensor):
    """Для пары пример-класс требуем обе оси даже при B == C."""
    return _axis_weight(values, tensor, tensor.shape[:2], "case_class_weight")


def class_indices(target, classes, ignore_index, valid_mask=None):
    """Проверяем только известные метки. Пропуски не участвуют даже в one_hot."""
    valid = target != ignore_index
    if valid_mask is not None:
        mask = torch.as_tensor(valid_mask, device=target.device)
        if target.ndim == 0 and mask.numel() == 1:
            mask = mask.reshape(())
        if target.ndim and mask.ndim == target.ndim + 1 and mask.shape[1] == 1:
            mask = mask.squeeze(1)
        valid = valid & mask.bool().expand_as(target)
    safe = torch.where(valid, target, 0)
    if safe.is_floating_point() and not torch.equal(safe, safe.round()):
        raise ValueError("Ожидаются целочисленные индексы классов")
    if ((safe < 0) | (safe >= classes)).any():
        raise ValueError("Индекс за пределами списка классов")
    return safe.long(), valid


def scalar(value):
    """Безопасно превращает scalar tensor или число в обычный float."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("Expected a scalar tensor")
        return float(value.detach().cpu().item())
    return float(value)
