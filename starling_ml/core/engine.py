"""Небольшой интерпретатор конфигурации и runtime-pipeline."""

import importlib

from .context import Context
from .config import read_config
from .validation import count


class Engine:
    """Создаёт модули, выводит setup-порядок и исполняет простой DSL.

    Ядро не знает, что такое loss, optimizer, эпоха или валидация. Оно умеет
    только вызвать модуль, отправить сигнал и исполнить общие конструкции
    управления потоком. Поэтому новые ML-сценарии добавляются модулями.
    """

    def __init__(
        self,
        constants=None,
        modules=None,
        contracts=None,
        pipeline=None,
        *,
        config=None,
        check=True,
    ):
        from ..analysis import _analyze

        # Сохраняем старый вызов с четырьмя секциями. Обе формы читаем один раз.
        if config is None:
            if modules is None and constants is not None:
                config = constants
            else:
                config = dict(
                    constants=constants or {},
                    modules=modules or {},
                    contracts=contracts or {},
                    pipeline=pipeline or [],
                )
        self.config = read_config(config)
        self.check = check
        self.analysis = _analyze(self.config, check=check).raise_for_errors()
        self.module_config = self.config.get("modules", {})
        self.pipeline = self.config.get("pipeline", [])
        self.contracts = self.config.get("contracts", {})
        self.context = Context(
            self.config.get("constants", {}), self.contracts, owners=self.analysis.owners
        )
        self.modules = {}
        self._closed = False
        self._is_setup = False
        self._build_modules()

    def setup(self):
        """Инициализирует модули в автоматически найденном порядке."""
        if self._is_setup:
            return self
        for name in self.analysis.setup_order:
            params = self._resolve(self.module_config[name].get("params", {}))
            self.modules[name].setup(**params)
        self._is_setup = True
        for module in self.modules.values():
            module.ready()
        return self

    def run(self):
        """Исполняет pipeline без скрытой перестановки runtime-шагов."""
        if self._closed:
            raise RuntimeError("Engine already closed; create a new Engine to resume")
        try:
            self.setup()
            self._run_steps(self.pipeline)
        except BaseException as exc:
            # Ошибка не маскируется ошибкой cleanup; задача close — освободить ресурсы.
            for module in reversed(list(self.modules.values())):
                try:
                    module.close()
                except Exception as cleanup_error:
                    if hasattr(exc, "add_note"):
                        exc.add_note(f"Cleanup {module.name}: {cleanup_error}")
            self._closed = True
            raise
        else:
            self.close()
        return self

    def state_dict(self):
        """Состояние принадлежит модулям: ядро не знает optimizer или scheduler."""
        return {name: module.state_dict() for name, module in self.modules.items()}

    def load_state_dict(self, state, strict=True):
        """Восстанавливает модули после setup, сохраняя явные границы владения."""
        if strict and set(state) != set(self.modules):
            raise ValueError("Checkpoint module names differ from configuration")
        for name, value in state.items():
            if name in self.modules:
                self.modules[name].load_state_dict(value)

    def close(self):
        """Освобождает ресурсы всех модулей даже при ошибке одного из них."""
        if self._closed:
            return
        self._closed = True
        errors = []
        for module in reversed(list(self.modules.values())):
            try:
                module.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def signal(self, signal, source=None, **payload):
        """Синхронно рассылает событие всем модулям."""
        for module in list(self.modules.values()):
            module.reaction(signal, source=source, **payload)

    def _build_modules(self):
        """Создаёт лёгкие Python-обёртки до тяжёлого setup."""
        for name, cfg in self.module_config.items():
            cls = self._import(cfg["class"])
            module = cls(self.context.view(name))
            module.name = name
            module._emit = self.signal
            module._snapshot = self.state_dict
            module._restore = self.load_state_dict
            self.modules[name] = module

    def _run_steps(self, steps, path="pipeline"):
        for index, step in enumerate(steps):
            op, value = next(iter(step.items()))
            location = f"{path}[{index}].{op}"
            try:
                self._run_step(op, value, location)
            except Exception as exc:
                # Сохраняем класс ошибки. У вложенного сбоя достаточно самого точного пути.
                if hasattr(exc, "add_note") and not getattr(exc, "__notes__", []):
                    target = f" {value}" if op == "call" else ""
                    exc.add_note(f"{location}{target}")
                raise

    def _run_step(self, op, value, path):
        if op == "call":
            self.modules[value]()
        elif op == "signal":
            event = {"name": value} if isinstance(value, str) else value
            self.signal(event["name"], source="Engine", **self._resolve(event.get("payload", {})))
        elif op == "when":
            if self._condition(value):
                self._run_steps(value["body"], path + ".body")
        elif op == "loop":
            for _ in range(count(self._resolve(value["count"]))):
                self._run_steps(value["body"], path + ".body")
        elif op == "iterate":
            source = self.modules[value["source"]]
            limit = self._limit(value, "max_iterations")
            i = 0
            while limit is None or i < limit:
                try:
                    source()
                except StopIteration:
                    break
                self._run_steps(value["body"], path + ".body")
                i += 1
        elif op == "while":
            self._while(value, path)

    def _limit(self, block, key):
        return count(self._resolve(block[key])) if key in block else None

    def _while(self, block, path):
        # Ограничение ожидания не урезает длинный запуск с успешными шагами.
        limit = self._limit(block, "max_iterations")
        patience = self._limit(block, "max_stalled")
        iterations = stalled = 0
        while self._condition(block):
            if limit is not None and iterations >= limit:
                raise RuntimeError(f"{path} reached max_iterations")
            if patience is not None and stalled >= patience:
                raise RuntimeError(f"{path}: нет прогресса по {block['progress']}")
            previous = self._resolve(block.get("progress"))
            self._run_steps(block["body"], path + ".body")
            iterations += 1
            if patience is not None:
                stalled = stalled + 1 if self._resolve(block["progress"]) == previous else 0

    def _condition(self, block):
        """Вычисляет простое условие без собственного языка выражений."""
        value = self._resolve(block["condition"])
        if "equals" in block:
            return value == self._resolve(block["equals"])
        if "not_equals" in block:
            return value != self._resolve(block["not_equals"])
        return bool(value)

    def _resolve(self, value):
        """Разрешает ссылки на константы и уже созданное состояние."""
        if isinstance(value, str):
            if value.startswith("$const:"):
                return self.context.constants[value[7:]]
            if value.startswith("$ctx:"):
                key = value[5:]
                if key not in self.context._data:
                    raise KeyError(f"Cannot resolve {value}: value does not exist yet")
                return self.context._data[key]
            return value
        if isinstance(value, (list, tuple)):
            return [self._resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: self._resolve(item) for key, item in value.items()}
        return value

    @staticmethod
    def _import(path):
        """Импортирует класс по строке package.module.Object."""
        module_name, object_name = path.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), object_name)
