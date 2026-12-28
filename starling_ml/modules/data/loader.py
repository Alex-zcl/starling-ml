"""Тонкий адаптер обычного Python/PyTorch DataLoader к Context."""

from collections.abc import Mapping
import warnings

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
        self.consumed = 0
        self.stateful = all(callable(getattr(loader, name, None))
                            for name in ("state_dict", "load_state_dict"))
        self.iterator = None

    def __call__(self):
        if self.iterator is None:
            self.iterator = iter(self.loader)
        try:
            batch = next(self.iterator)
        except StopIteration:
            if not self.cycle:
                raise
            self.consumed = 0
            self.iterator = iter(self.loader)
            batch = next(self.iterator)

        publish_batch(self.context, self.outputs, batch)
        # Учитываем только переданные в Context батчи, а не очередь prefetch.
        self.consumed += 1

    def reaction(self, signal, source=None, **payload):
        if signal in self.reset_on:
            self.iterator = None
            self.consumed = 0

    def state_dict(self):
        state = {"consumed": self.consumed}
        if self.stateful:
            state["loader"] = self.loader.state_dict()
        else:
            warnings.warn("DataLoader без state_dict/load_state_dict: позиция и shuffle не гарантированы")
        if getattr(self.loader, "num_workers", 0):
            warnings.warn("Восстановление prefetch и RNG рабочих процессов зависит от DataLoader")
        return state

    def load_state_dict(self, state):
        if not state:
            return
        self.iterator = None
        self.consumed = state["consumed"]
        if "loader" in state:
            if not self.stateful:
                raise ValueError("Для восстановления нужен DataLoader с load_state_dict")
            self.loader.load_state_dict(state["loader"])
        else:
            warnings.warn("Повторный пропуск батчей не восстанавливает случайность DataLoader")
            self.iterator = iter(self.loader)
            for _ in range(self.consumed):
                next(self.iterator)
