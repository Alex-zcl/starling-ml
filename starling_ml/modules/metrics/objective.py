"""Loss за полную валидацию, включая последний неполный батч."""

import torch

from ...core.module import Module
from ...ops.objectives import objective_for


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
            if self.total is None:
                raise ValueError("Валидация завершилась без единого батча")
            self.context[self.output] = self.total.value().item()
            self.total = None
