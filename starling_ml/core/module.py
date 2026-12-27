"""Минимальный базовый класс runtime-модуля."""


class Module:
    """Единица работы движка с необязательными setup/call/reaction.

    Класс намеренно почти пустой: новый модуль должен описывать только свою
    работу, а не наследовать сложный жизненный цикл большого Trainer-класса.

    Например, счётчик расширения публикует local_errors. После локального
    цикла, до чтения total_errors, на всех процессах вызовите sync_errors::

        cfg["modules"]["sync_errors"] = {
            "class": "starling_ml.distributed.Synchronize",
            "params": dict(input="local_errors", output="total_errors", operation="sum"),
        }
        cfg["contracts"]["sync_errors"] = dict(reads=["local_errors"], creates=["total_errors"])
        # В pipeline: {"call": "sync_errors"}

    Внутри модуля можно вызвать global_sum из starling_ml.distributed напрямую.
    """

    # Даже у одинаковых сетей буферы и накопители могут различаться между процессами.
    checkpoint_scope = "local"

    def __init__(self, context):
        self.context = context
        self.name = None
        self._emit = None

    def setup(self, **params):
        """Создаёт тяжёлые объекты после разрешения setup-зависимостей."""

    def __call__(self):
        """Выполняет одну runtime-операцию модуля."""

    def reaction(self, signal, source=None, **payload):
        """Необязательно реагирует на широковещательное событие."""

    def signal(self, signal, **payload):
        """Рассылает событие, не зная список его получателей."""
        self._emit(signal, source=self.name, **payload)

    def _after_signals(self, callback):
        """Движок откладывает действие до окончания рассылки. Отдельный модуль выполняет сразу."""
        callback()

    def ready(self):
        """Вызывается после setup всех модулей; подходит для checkpoint restore."""

    def check_finished(self):
        """Проверяет результат успешного pipeline до освобождения ресурсов."""

    def close(self):
        """Освобождает ресурсы; реализация должна быть идемпотентной."""

    def checkpoint_ready(self):
        """Можно ли сохранить модуль без промежуточного графа?"""
        return True

    def state_dict(self):
        """Stateful-модуль явно описывает своё состояние вместо pickle всего объекта."""
        if not hasattr(self.context, "creates"):
            return {}
        creates = sorted(self.context.creates)
        return {
            key: self.context[key].state_dict()
            for key in creates
            if self.context.has(key) and hasattr(self.context[key], "state_dict")
        }

    def load_state_dict(self, state):
        for key, value in state.items():
            obj = self.context[key]
            if not hasattr(obj, "load_state_dict"):
                raise ValueError(f"{type(self).__name__} cannot restore {key}")
            obj.load_state_dict(value)
