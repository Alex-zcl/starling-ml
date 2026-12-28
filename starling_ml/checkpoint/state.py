"""Разделение состояния не меняет формат, который видит автор модуля."""


def split_state(modules, scopes):
    shared, local = {}, {}
    destinations = {"shared": shared, "local": local}
    for name, value in modules.items():
        scope = scopes[name]
        if isinstance(scope, dict):
            # Сохраняем даже пустой словарь, чтобы вызвать load_state_dict один раз.
            local[name] = {}
            for key, item in value.items():
                target = scope.get(key, "local")
                if target != "none":
                    destinations[target].setdefault(name, {})[key] = item
        elif scope != "none":
            destinations[scope][name] = value
    return shared, local


def merge_state(shared, local, scopes):
    result = {}
    for name, scope in scopes.items():
        if isinstance(scope, dict):
            result[name] = {**shared.get(name, {}), **local[name]}
        elif scope != "none":
            result[name] = (shared if scope == "shared" else local)[name]
    return result
