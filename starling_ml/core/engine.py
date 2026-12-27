"""Небольшой интерпретатор конфигурации и runtime-pipeline."""

import importlib
from collections import deque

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
        self._events = deque()
        self._after = deque()
        self._settled = deque()
        self.source_config = self.config
        self._dispatching = False
        self._opened = []
        self._ready_callbacks = []
        self._closed = False
        self._is_setup = False
        self._build_modules()
        self.resuming = any(getattr(m, "restores_state", False) for m in self.modules.values())

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Engine already closed")
        return self

    def __exit__(self, exc_type, error, traceback):
        self._close(error)

    def setup(self):
        """При сбое закрываем и модуль, успевший открыть лишь часть ресурсов."""
        if self._closed:
            raise RuntimeError("Engine already closed")
        if self._is_setup:
            return self
        try:
            for name in self.analysis.setup_order:
                params = self._resolve(self.module_config[name].get("params", {}))
                module = self.modules[name]
                self._opened.append(module)
                module.resuming = self.resuming
                module.setup(**params)
            for module in self.modules.values():
                module.ready()
            # Состояние загружается после инициализации всех генераторов и ресурсов.
            for callback in self._ready_callbacks:
                callback()
        except BaseException as error:
            self._close(error)
            raise
        self._is_setup = True
        return self

    def run(self):
        """Внешний и ручной запуски используют одну и ту же очистку."""
        with self:
            self.setup()
            self._run_steps(self.pipeline)
            for module in self.modules.values():
                module.check_finished()
        return self

    def state_dict(self):
        """Состояние принадлежит модулям: ядро не знает optimizer или scheduler."""
        # Даже вызов state_dict у внешнего журнала может обратиться к SDK.
        return {
            name: {} if getattr(module, "checkpoint_scope", "local") == "none" else module.state_dict()
            for name, module in self.modules.items()
        }

    def _checkpoint_ready(self):
        # Любой владелец незавершённого состояния может отложить общий снимок.
        return all(module.checkpoint_ready() for module in self.modules.values())

    def checkpoint_scopes(self, state=None):
        """Области описывают хранение. Синхронизацией по-прежнему управляет модуль."""
        scopes = {}
        for name, module in self.modules.items():
            scope = getattr(module, "checkpoint_scope", "local")
            if isinstance(scope, dict):
                if state is not None and not isinstance(state[name], dict):
                    raise TypeError(f"{name}: для checkpoint_scope по ключам нужен словарь")
                values = scope.values()
            else:
                values = [scope]
            for value in values:
                if value not in ("shared", "local", "none"):
                    raise ValueError(f"{name}: неизвестный checkpoint_scope {value!r}")
            scopes[name] = scope
        return scopes

    def load_state_dict(self, state, strict=True):
        """Восстанавливает модули после setup, сохраняя явные границы владения."""
        ignored = {n for n, scope in self.checkpoint_scopes().items() if scope == "none"}
        if strict and set(state) - ignored != set(self.modules) - ignored:
            raise ValueError("Checkpoint module names differ from configuration")
        for name, value in state.items():
            if name in self.modules and name not in ignored:
                self.modules[name].load_state_dict(value)

    def close(self):
        self._close(None)

    def _close(self, original):
        if self._closed:
            return
        self._closed = True
        failure = original
        # Зависимый модуль освобождает ресурс до закрытия его поставщика.
        for module in reversed(self._opened):
            try:
                module.close()
            except Exception as error:
                if failure is None:
                    failure = error
                elif hasattr(failure, "add_note"):
                    failure.add_note(f"close({module.name}): {error}")
        if original is None and failure is not None:
            raise failure

    def signal(self, signal, source=None, **payload):
        """Сначала все получают текущее событие, затем вложенные в порядке отправки."""
        self._events.append((signal, source, payload))
        if self._dispatching:
            return
        self._dispatching = True
        recent = deque(maxlen=8)
        try:
            # Лимит относится к одной цепочке, а не ко всему эксперименту.
            for _ in range(10000):
                if self._events:
                    name, sender, data = self._events.popleft()
                    recent.append(name)
                    for module in self.modules.values():
                        module.reaction(name, source=sender, **data)
                elif self._after:
                    # Например, принимаем решение об остановке после всех метрик.
                    callback = self._after.popleft()
                    callback()
                elif self._settled:
                    # Наблюдатели видят итог всех зависимых событий и отложенных решений.
                    self._settled.popleft()()
                else:
                    return
            raise RuntimeError(f"Слишком длинная цепочка сигналов: {list(recent)}")
        finally:
            self._dispatching = False
            self._events.clear()
            self._after.clear()
            self._settled.clear()

    def _build_modules(self):
        """Создаёт лёгкие Python-обёртки до тяжёлого setup."""
        for name, cfg in self.module_config.items():
            cls = self._import(cfg["class"])
            module = cls(self.context.view(name))
            module.name = name
            module._emit = self.signal
            module._after_signals = self._after.append
            module._params = cfg.get("params", {})
            module._after_ready = self._ready_callbacks.append
            module._after_settled = self._settled.append
            module._source_config = lambda: self.source_config
            module._checkpoint_ready = self._checkpoint_ready
            module._scopes = self.checkpoint_scopes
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
