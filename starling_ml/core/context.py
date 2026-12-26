"""Управляемый общий контекст эксперимента."""

from types import MappingProxyType


def freeze(value):
    """Замораживает только конфигурационные контейнеры, не копируя ML-объекты."""
    if isinstance(value, dict):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(freeze(item) for item in value)
    return value


def owners_of(contracts):
    # При прямом создании Context действуют те же правила, что и в анализаторе.
    owners = {}
    for module, contract in contracts.items():
        for key in contract.get("creates", ()):
            if key in owners:
                raise ValueError(f"{key!r} уже создаёт {owners[key]}, второй владелец {module}")
            owners[key] = module
    return owners


def readable_keys(contract):
    return frozenset().union(
        *(contract.get(k, ()) for k in ("creates", "reads", "updates", "mutates"))
    )


class Context:
    """Общие данные. Контракт определяет права каждого представления."""

    def __init__(self, constants, contracts, *, owners=None):
        self.constants = freeze(dict(constants))
        self._data = {}
        self._owners = owners_of(contracts) if owners is None else dict(owners)
        self._contracts = {
            name: {kind: frozenset(keys) for kind, keys in contract.items()}
            for name, contract in contracts.items()
        }

    @property
    def data(self):
        """Возвращает read-only представление всех runtime-данных."""
        return MappingProxyType(self._data)

    def view(self, module):
        """Создаёт ограниченное представление контекста для одного модуля."""
        return ContextView(self, module)


class ContextView:
    """Проверяет права конкретного модуля при каждом чтении и записи."""

    def __init__(self, context, module):
        self._context = context
        self.module = module
        # Один раз при создании представления, а не для каждого чтения тензора.
        contract = context._contracts[module]
        self.creates = contract.get("creates", frozenset())
        self._updates = contract.get("updates", frozenset())
        self._mutable = self.creates.union(contract.get("mutates", ()))
        self._readable = readable_keys(contract)

    def const(self, key):
        """Читает неизменяемую константу эксперимента."""
        return self._context.constants[key]

    def has(self, key):
        """Проверяет наличие разрешённого ключа без чтения его значения."""
        self._check_read_permission(key)
        return key in self._context._data

    def __getitem__(self, key):
        self._check_read_permission(key)
        if key not in self._context._data:
            raise KeyError(f"'{key}' does not exist yet")
        return self._context._data[key]

    def mutable(self, key):
        """Проверяет объявленное право изменить объект по ссылке.

        Обычный reads не является защитной proxy: пользовательский Python-код
        обязан соблюдать контракт. Встроенные адаптеры объявляют mutates явно.
        """
        if key not in self._mutable:
            raise PermissionError(f"{self.module} cannot mutate '{key}'")
        return self[key]

    def get(self, key, default=None):
        """Возвращает значение или default, если разрешённый ключ ещё не создан."""
        try:
            return self[key]
        except KeyError:
            return default

    def _check_write(self, key):
        if key in self.creates:
            return
        if key not in self._context._data:
            raise PermissionError(f"{self.module} cannot create '{key}'")
        if key not in self._updates:
            raise PermissionError(f"{self.module} cannot update '{key}'")

    def __setitem__(self, key, value):
        self._check_write(key)
        self._context._data[key] = value

    def update(self, values):
        """Сначала проверяем весь набор, иначе у батча может остаться старая метка."""
        for key in values:
            self._check_write(key)
        self._context._data.update(values)

    def _check_read_permission(self, key):
        if key not in self._readable:
            raise PermissionError(f"{self.module} cannot read '{key}'")
