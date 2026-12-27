"""Loss за полную валидацию, включая последний неполный батч."""

import torch
import torch.distributed as dist

from ...core.module import Module
from ...distributed import collective_device, global_sum
from ...ops.objectives import objective_for


def _phase_value(total):
    """Пустой процесс участвует в тех же суммах, не создавая фиктивный батч."""
    if not dist.is_initialized():
        if total is None:
            raise ValueError("Валидация завершилась без единого батча")
        return total.value().item()

    # Передаём только формы и dtype. Замыкания finish остаются в своём процессе.
    layout = None if total is None else [(x.shape, x.dtype) for x in total.stats]
    layouts = [None] * dist.get_world_size()
    dist.all_gather_object(layouts, layout)
    source = next((i for i, item in enumerate(layouts) if item is not None), None)
    if source is None:
        raise ValueError("Валидация завершилась без единого батча")
    if any(item is not None and item != layouts[source] for item in layouts):
        raise ValueError("Несовместимые статистики валидации")

    if total is None:
        for shape, dtype in layouts[source]:
            global_sum(torch.zeros(shape, dtype=dtype, device=collective_device()))
        value = 0.0
    else:
        value = total.value(distributed=True).item()
    if None in layouts:
        result = torch.tensor(value, dtype=torch.float64, device=collective_device())
        dist.broadcast(result, src=source)
        return result.item()
    return value


class ObjectiveMetric(Module):
    def setup(self, loss="validation.loss", output="metrics.validation.loss", normalizer=None):
        self.loss = loss
        self.output = output
        self.normalizer = normalizer
        self.total = None

    @torch.no_grad()
    def __call__(self):
        # У Dice и CE разные знаменатели. Каждый Objective сам знает, как объединять свои суммы.
        den = self.context[self.normalizer] if self.normalizer is not None else None
        batch = objective_for(self.context[self.loss], den).detached()
        self.total = batch if self.total is None else self.total.merge(batch)

    def reaction(self, signal, source=None, **payload):
        if signal == "validation_start":
            self.total = None
        if signal == "validation_end":
            self.context[self.output] = _phase_value(self.total)
            self.total = None
