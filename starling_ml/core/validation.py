"""Общие проверки структуры. Они не создают моделей и не читают батчи."""

from collections.abc import Mapping


def refs(value, prefix):
    """Ищем ссылки и во вложенных kwargs, сохраняя порядок конфига."""
    if isinstance(value, str) and value.startswith(prefix):
        yield value[len(prefix) :]
    elif isinstance(value, Mapping):
        yield from refs(list(value.values()), prefix)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from refs(item, prefix)


def setup_order(dependencies):
    """Независимые модули одного уровня идут в порядке объявления."""
    remaining = dict(dependencies)
    order = []
    while remaining:
        ready = [name for name, deps in remaining.items() if not deps.intersection(remaining)]
        if not ready:
            raise ValueError(f"Цикл зависимостей между модулями {list(remaining)}")
        for name in ready:
            del remaining[name]
        order.extend(ready)
    return order


def count(value, minimum=0):
    # int(1.5) и int(True) тихо изменили бы план эксперимента.
    if type(value) is not int or value < minimum:
        raise ValueError(f"Ожидается целое число от {minimum}, получено {value!r}")
    return value


# Поля, доступные в каждом блоке. Неизвестные опции чаще всего означают опечатку.
FIELDS = {
    "loop": ("count",),
    "iterate": ("source", "max_iterations"),
    "when": ("condition", "equals", "not_equals"),
    "while": ("condition", "equals", "not_equals", "max_iterations", "progress", "max_stalled"),
}


def validate_steps(items, modules, params, report, location="pipeline"):
    """Возвращает события из явного pipeline для проверок стандартных сценариев."""
    add = report.add
    signals = set()
    if not isinstance(items, (list, tuple)):
        add("error", "PIPELINE", location, "Ожидается список шагов.")
        return signals
    for i, step in enumerate(items):
        loc = f"{location}[{i}]"
        if not isinstance(step, Mapping) or len(step) != 1:
            add("error", "STEP", loc, "Шаг содержит ровно одну операцию.")
            continue
        op, value = next(iter(step.items()))
        if op == "call":
            if not isinstance(value, str) or value not in modules:
                add("error", "CALL", loc, f"Неизвестный модуль {value}.")
        elif op == "signal":
            event = value if isinstance(value, Mapping) else {"name": value}
            name = event.get("name")
            payload = event.get("payload", {})
            if not isinstance(name, str) or not name or set(event) - {"name", "payload"}:
                add("error", "SIGNAL", loc, "Нужно имя события или {name, payload}.")
            else:
                signals.add(name)
            if (
                not isinstance(payload, Mapping)
                or not all(isinstance(k, str) for k in payload)
                or {"source", "signal"}.intersection(payload)
            ):
                add("error", "PAYLOAD", loc, "Нужен словарь без полей source и signal.")
        elif op in FIELDS:
            fields = FIELDS[op]
            if not isinstance(value, Mapping) or fields[0] not in value or "body" not in value:
                add("error", "BLOCK", loc, f"Нужны {fields[0]} и body.")
                continue
            if set(value) - {"body", *fields}:
                add("error", "BLOCK_KEY", loc, f"Неизвестное поле блока {op}.")
            if "equals" in value and "not_equals" in value:
                add("error", "CONDITION", loc, "Выберите либо equals, либо not_equals.")
            for key in ("count", "max_iterations", "max_stalled"):
                limit = value.get(key)
                if key not in value or (isinstance(limit, str) and limit.startswith("$ctx:")):
                    continue
                try:
                    count(limit)
                except ValueError as exc:
                    add("error", "LIMIT", f"{loc}.{op}.{key}", str(exc))
            if op == "while":
                if ("progress" in value) != ("max_stalled" in value):
                    add("error", "PROGRESS", loc, "Укажите progress и max_stalled вместе.")
                if "max_iterations" not in value and "max_stalled" not in value:
                    add("warning", "UNBOUNDED_LOOP", loc, "Нет ограничения числа итераций.")
            if op == "iterate":
                source = value["source"]
                if not isinstance(source, str) or source not in modules:
                    add("error", "SOURCE", loc, "Неизвестный источник iterate.")
                elif "max_iterations" not in value:
                    cls = modules[source]["class"].split(".")[-1]
                    cycle = params[source].get("cycle", cls == "BatchSource")
                    if cls in {"BatchSource", "DataLoaderSource"} and cycle is True:
                        add(
                            "error",
                            "CYCLIC_SOURCE",
                            loc,
                            f"{source}: задайте cycle=false или max_iterations.",
                        )
            signals.update(
                validate_steps(value["body"], modules, params, report, f"{loc}.{op}.body")
            )
        else:
            add("error", "OPERATION", loc, f"Неизвестная операция {op}.")
    return signals
