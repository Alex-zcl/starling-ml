"""Тонкий адаптер обычного Python/PyTorch DataLoader к Context."""

from collections.abc import Mapping

from ...core.module import Module


def publish_batch(context, outputs, batch):
    """Сначала собираем все поля. Ошибка в одном поле не должна смешать два батча."""
    if isinstance(outputs, Mapping):
        values = {dst: batch[src] for dst, src in outputs.items()}
    else:
        if len(set(outputs)) != len(outputs):
            raise ValueError("Повторные ключи батча")
        values = dict(zip(outputs, batch, strict=True))
    context.update(values)


class DataLoaderSource(Module):
    """Берёт следующий batch и раскладывает его по указанным Context keys.

    При cycle=False модуль поднимает StopIteration. Engine.iterate использует
    это стандартное поведение и не требует отдельного протокола dataloader-а.
    """

    def setup(
        self,
        loader,
        outputs,
        cycle=False,
        reset_on=None,
    ):
        self.loader = loader
        self.outputs = outputs
        self.cycle = bool(cycle)
        self.reset_on = set(reset_on or [])
        self.iterator = iter(loader)

    def __call__(self):
        try:
            batch = next(self.iterator)
        except StopIteration:
            if not self.cycle:
                raise
            self.iterator = iter(self.loader)
            batch = next(self.iterator)

        publish_batch(self.context, self.outputs, batch)

    def reaction(self, signal, source=None, **payload):
        if signal in self.reset_on:
            self.iterator = iter(self.loader)
