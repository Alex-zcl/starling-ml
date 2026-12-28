"""Сравнение плана до применения весов и состояния оптимизатора."""

from pathlib import Path
import warnings

from ..analysis import _resolve_constants
from ..core.config import read_config
from .storage import resolve, verify


# Отсутствие state_dict не делает вычислительный модуль пассивным.
PASSIVE = {
    "starling_ml.modules.monitoring.basic.ConsoleLogger",
    "starling_ml.modules.monitoring.progress.TqdmReporter",
    "starling_ml.modules.monitoring.files.TextFileLogger",
    "starling_ml.modules.monitoring.files.RunDirectoryManager",
    "starling_ml.integrations.tensorboard.TensorBoardLogger",
    "starling_ml.integrations.clearml.ClearMLLogger",
    "starling_ml.modules.monitoring.checkpoint.LoadCheckpoint",
}
OUTPUTS = {
    "starling_ml.modules.monitoring.checkpoint.CheckpointManager":
        ("directory", "every_steps", "every_minutes", "keep", "save_on_exit"),
    "starling_ml.modules.monitoring.checkpoint.Checkpoint": ("path", "signal"),
    "starling_ml.modules.saving.model.ModelSaver": ("directory", "every_steps", "signal", "keep"),
}


def saved_config(path):
    directory = resolve(path)
    if directory.is_dir() and "config.yaml" in verify(directory)["files"]:
        return read_config(directory / "config.yaml")
    raise ValueError("Нет config.yaml. Передайте исходный config, проверить весь план нельзя")


def _different(path, old, new):
    raise ValueError(f"{path}: сохранено {old!r}, задано {new!r}. "
                     "Верните исходное значение или начните новый запуск с pretrained")


def _compare(path, old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in dict.fromkeys([*old, *new]):
            if key not in old or key not in new:
                _different(f"{path}.{key}", old.get(key, "<нет>"), new.get(key, "<нет>"))
            _compare(f"{path}.{key}", old[key], new[key])
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            _compare(f"{path}[{i}]", a, b)
    elif type(old) is not type(new) or old != new:
        _different(path, old, new)


def _plan(config):
    constants = config.get("constants", {})
    modules, contracts = {}, {}
    for name, spec in config["modules"].items():
        cls = spec["class"]
        if cls in PASSIVE:
            continue
        params = _resolve_constants(spec.get("params", {}), constants)
        for key in OUTPUTS.get(cls, ()):
            params.pop(key, None)
        modules[name] = {"class": cls, "params": params}
        contracts[name] = config["contracts"][name]
    return modules, contracts, _resolve_constants(config["pipeline"], constants)


def check_plan(saved, current, step):
    before, contracts, pipeline = _plan(saved)
    after, new_contracts, new_pipeline = _plan(current)
    _compare("modules.order", list(before), list(after))
    extended = False
    for name, spec in before.items():
        if spec["class"] != "starling_ml.modules.control.run.RunManager":
            continue
        old = spec["params"]["max_steps"]
        new = after[name]["params"].get("max_steps")
        if type(new) is int and new > old:
            # Остальные ссылки на max_steps (например, в scheduler) сравниваются как обычно.
            spec["params"]["max_steps"] = new
            extended = step >= old
    _compare("modules", before, after)
    _compare("contracts", contracts, new_contracts)
    _compare("pipeline", pipeline, new_pipeline)
    if extended:
        warnings.warn("Продление завершённого плана сохраняет уже проведённую финальную валидацию")
    # Пользовательские модули могут читать константы напрямую через context.const.
    for key, value in saved.get("constants", {}).items():
        if key != "max_steps":
            _compare(f"constants.{key}", value, current.get("constants", {}).get(key))


def compatible_state(state, path, config):
    modules = state["modules"]
    info = state.get("manifest", {})
    if "config.yaml" not in info.get("files", {}):
        warnings.warn("Без config.yaml нельзя проверить весь план, включая параметры LR и Loss")
        return modules

    original = read_config(Path(path) / "config.yaml")
    check_plan(original, config, info["step"])
    # Старый журнал может отсутствовать. Все остальные имена проверит Engine.
    return {name: value for name, value in modules.items()
            if original["modules"].get(name, {}).get("class") not in PASSIVE}
