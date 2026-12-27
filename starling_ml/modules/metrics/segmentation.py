"""Накопительные segmentation-метрики для произвольной фазы."""

import torch
import torch.distributed as dist

from ...core.module import Module
from ...distributed import collective_device, global_sum
from ...ops.objectives import divide
from ...ops.metrics import metrics_from_stats, multiclass_stats, multilabel_stats


class SegmentationMetrics(Module):
    """Накапливает pixel statistics и публикует их по lifecycle-сигналу.

    Один и тот же класс используется для train и validation. Различаются лишь
    входные ключи, prefix и события reset/finalize, поэтому логика не дублируется.
    """

    def setup(
        self,
        num_classes,
        prediction="model.logits",
        target="batch.mask",
        mode="multilabel",
        threshold=0.5,
        prefix="metrics.validation",
        phase="validation",
        reset_on="validation_start",
        finalize_on="validation_end",
        valid_mask=None,
        ignore_index=-100,
        image_iou=None,
    ):
        self.image_iou = image_iou
        self.valid_mask, self.ignore_index = valid_mask, ignore_index
        self.num_classes = int(num_classes)
        self.prediction = prediction
        self.target = target
        self.mode = mode
        self.threshold = threshold
        self.prefix = prefix
        self.phase = phase
        self.reset_on = reset_on
        self.finalize_on = finalize_on
        self.reset()

    def reset(self):
        """Удаляет накопленные counters, не меняя опубликованные метрики."""
        self.tp = self.fp = self.fn = self.tn = None
        self.image_sum = self.image_count = None

    def __call__(self):
        logits = self.context[self.prediction].detach()
        target = self.context[self.target].detach()

        mask = self.context[self.valid_mask] if self.valid_mask else None
        if self.mode in {"multilabel", "binary"}:
            stats = multilabel_stats(logits, target, self.threshold, mask, self.ignore_index,
                                     per_image=bool(self.image_iou))
        elif self.mode == "multiclass":
            stats = multiclass_stats(logits, target, self.num_classes, mask, self.ignore_index,
                                     per_image=bool(self.image_iou))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        if self.image_iou:
            # Пропускаем пары изображение-класс с пустым объединением.
            tp, fp, fn, _ = stats
            union = tp + fp + fn
            if self.image_sum is None:
                self.image_sum = tp.new_zeros(self.num_classes)
                self.image_count = tp.new_zeros(self.num_classes)
            # torch.load читает статистики на CPU, следующий батч может быть на GPU.
            self.image_sum = self.image_sum.to(tp.device)
            self.image_count = self.image_count.to(tp.device)
            self.image_sum += divide(tp, union).sum(0)
            self.image_count += (union > 0).sum(0)
            stats = tuple(value.sum(0) for value in stats)

        if self.tp is None:
            self.tp, self.fp, self.fn, self.tn = [value.clone() for value in stats]
        else:
            for current, value in zip((self.tp, self.fp, self.fn, self.tn), stats):
                current += value.to(current.device)

    def reaction(self, signal, source=None, **payload):
        # Сначала публикуем старое окно, затем reset. Это важно, когда один сигнал
        # одновременно означает конец train-окна и начало validation.
        phase_matches = payload.get("phase") in {None, self.phase}
        if (signal == self.finalize_on and phase_matches) or (signal == "run_end" and self.phase == "train"):
            self._publish()
        elif signal == self.reset_on and phase_matches:
            self.reset()

    def _publish(self):
        """Записывает tensors и mean-scalars, затем посылает metrics_ready."""
        values = [self.tp, self.fp, self.fn, self.tn]
        if self.image_iou:
            values.extend((self.image_sum, self.image_count))
        if dist.is_initialized():
            # Отличаем отсутствие батчей от батчей, полностью закрытых маской.
            stats = torch.zeros(len(values) + 1, self.num_classes, device=collective_device(),
                                dtype=torch.float32)
            if self.tp is not None:
                stats[0] = 1
                stats[1:] = torch.stack(values)
            stats = global_sum(stats)
            if not stats[0, 0]:
                return
            values = stats[1:]
        elif self.tp is None:
            return

        metrics = metrics_from_stats(*values[:4])
        if self.image_iou:
            self.context[self.image_iou] = divide(values[4], values[5])
        for name, value in metrics.items():
            self.context[f"{self.prefix}.{name}"] = value
            self.context[f"{self.prefix}.{name}_mean"] = value.mean().item()

        self.reset()
        self.signal("metrics_ready", phase=self.phase, prefix=self.prefix)

    def state_dict(self):
        # Незавершённое train-окно переживает resume без потери counters.
        keys = ["tp", "fp", "fn", "tn"]
        if self.image_iou:
            keys.extend(("image_sum", "image_count"))
        return {key: getattr(self, key) for key in keys}

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value)
