"""Файлы полного снимка. Загружайте только доверенные эксперименты."""

import hashlib
import json
import os
import platform
import shutil
import warnings
from pathlib import Path
import re
from uuid import uuid4

import torch
import torch.distributed as dist
import yaml

from ..distributed import is_main_process
from .rng import capture_rng, preserve_rng
from .state import merge_state, split_state


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest()}


def _private(key):
    return re.search(r"password|secret|token$|api[_-]?key|credential|access_key", str(key), re.I)


def _portable(value):
    if isinstance(value, dict):
        return all(not _private(k) and _portable(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(map(_portable, value))
    return value is None or type(value) in (str, bool, int, float)


def _check_state(value, path="modules"):
    # Нельзя незаметно запаковать в снимок Dataset, модель целиком или живой SDK.
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, (int, float, str)) or (_private(key) and isinstance(item, (str, bytes))):
                raise ValueError(f"{path}: недопустимый ключ состояния")
            _check_state(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            _check_state(item, f"{path}[{i}]")
    elif value is not None and not isinstance(value, (bool, int, float, str, bytes, torch.Tensor,
                                                       torch.dtype, torch.device)):
        raise TypeError(f"{path}: сохраните данные вместо {type(value).__name__}")


def _write_parts(directory, snapshot, scopes, config):
    rng = capture_rng()
    modules = snapshot()
    layout = scopes(modules)
    shared, local = split_state(modules, layout)
    _check_state(local)
    torch.save(dict(modules=local, rank=rank(), **rng), directory / f"rank_{rank()}.pt")
    if is_main_process():
        _check_state(shared)
        torch.save(shared, directory / "shared.pt")
        # Не сериализуем живые объекты и не публикуем секреты из параметров.
        if config is not None and _portable(config):
            data = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
            (directory / "config.yaml").write_text(data, encoding="utf-8")
    return layout


def _files(size):
    return ["shared.pt", *(f"rank_{i}.pt" for i in range(size))]


def _manifest(directory, step, layout, experiment_id):
    from .. import __version__

    names = _files(world_size())
    if (directory / "config.yaml").exists():
        names.append("config.yaml")
    data = dict(
        format_version=2, library=__version__, python=platform.python_version(),
        torch=str(torch.__version__), cuda=torch.version.cuda, experiment_id=experiment_id,
        step=step, world_size=world_size(), scopes=layout,
        files={name: fingerprint(directory / name) for name in names},
    )
    (directory / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _collect(value):
    if world_size() == 1:
        return [value]
    results = [None] * world_size()
    dist.all_gather_object(results, value)
    return results


def coordinated(action, *, main_only=False):
    """Передаём только ошибки и небольшие метаданные. Тайм-аут задаёт группа DDP."""
    if world_size() == 1:
        return action()
    result = error = None
    if not main_only or is_main_process():
        try:
            result = action()
        except Exception as exc:
            error = f"rank {rank()}: {type(exc).__name__}: {exc}"
    replies = _collect((error, result if main_only else None))
    for failure, _ in replies:
        if failure:
            raise RuntimeError(failure)
    return replies[0][1] if main_only else result


def _sync(path):
    # На POSIX синхронизируем также записи каталога после rename.
    if path.is_dir() and os.name != "posix":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _pointer(path, data):
    temporary = path.with_name(f".last-{uuid4().hex}")
    try:
        temporary.write_text(json.dumps(data), encoding="utf-8")
        _sync(temporary)
        temporary.replace(path)
        _sync(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _history(root, experiment_id):
    # История содержит только опубликованные поколения этого эксперимента.
    try:
        index = json.loads((root / "last.json").read_text(encoding="utf-8"))
        if index["experiment_id"] == experiment_id:
            return [n for n in index["history"] if _valid_name(n)]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return []


def _valid_name(name):
    return isinstance(name, str) and Path(name).name == name and not name.startswith(".")


def _publish(temp, target, step, layout, experiment_id, keep):
    root = target.parent
    previous = _history(root, experiment_id)
    for part in temp.iterdir():
        _sync(part)
    _manifest(temp, step, layout, experiment_id)
    _sync(temp / "manifest.json")
    _sync(temp)
    # Повтор того же шага не перезаписывает существующий каталог.
    if target.exists():
        target = root / f"{target.name}_{uuid4().hex}"
    temp.rename(target)
    _sync(root)
    history = [target.name, *previous]
    _pointer(root / "last.json", dict(path=target.name, step=step, experiment_id=experiment_id,
                                      history=history[:keep]))
    if keep is not None:
        for name in history[keep:]:
            old = root / name
            try:
                info = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
                if info["experiment_id"] == experiment_id and old != target:
                    shutil.rmtree(old)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                warnings.warn(f"Не удалось очистить {old}: {exc}")
    return target


@preserve_rng()
def save_v2(snapshot, scopes, path, step, config=None, *, experiment_id=None, keep=None):
    if keep is not None and (type(keep) is not int or keep < 1):
        raise ValueError("keep должен быть положительным")
    path = Path(path)
    if len(set(_collect((step, str(path.absolute()))))) != 1:
        raise ValueError("Процессы выбрали разные шаги или каталоги")

    def prepare():
        temp = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
        temp.mkdir(parents=True)
        return temp, experiment_id or uuid4().hex

    temp, identity = coordinated(prepare, main_only=True)
    try:
        layout = coordinated(lambda: _write_parts(temp, snapshot, scopes, config))
        return coordinated(lambda: _publish(temp, path, step, layout, identity, keep), main_only=True)
    finally:
        if is_main_process() and temp.exists():
            shutil.rmtree(temp, ignore_errors=True)


def resolve(path):
    """Откат разрешён только при автоматическом поиске, до проверки конфигурации."""
    path = Path(path)
    if path.name == "last":
        path = path.parent / "checkpoints" / "last.json"
    if path.name.endswith(".tmp") and path.is_dir():
        raise ValueError("Временный каталог не является завершённым снимком")
    if path.name != "last.json":
        return path
    root = path.parent
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
        entries = [index["path"], *index["history"]]
        identity = index["experiment_id"]
        if not all(_valid_name(name) for name in entries):
            raise ValueError("Неверное имя поколения")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        warnings.warn(f"Не удалось прочитать {path}: {exc}. Поиск по каталогам")
        entries = [d.name for d in sorted(root.glob("step_*"), key=lambda p: p.stat().st_mtime_ns,
                                          reverse=True) if d.is_dir()]
        identity = None
    for name in dict.fromkeys(entries):
        if not _valid_name(name):
            continue
        try:
            data = verify(root / name)
            if identity is not None and data["experiment_id"] != identity:
                continue
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.warn(f"Пропускаем {name}: {exc}")
            continue
        if name != entries[0] or identity is None:
            warnings.warn(f"Восстановление из {name}, фактический шаг {data['step']}")
        return root / name
    raise ValueError(f"Нет исправных снимков для {path}")


def verify(directory):
    data = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format_version") != 2:
        raise ValueError("Unknown checkpoint format")
    if (type(data.get("world_size")) is not int or data["world_size"] < 1
            or type(data.get("step")) is not int or not isinstance(data.get("scopes"), dict)
            or not isinstance(data.get("files"), dict) or not data.get("experiment_id")):
        raise ValueError(f"Неполный manifest.json в {directory}")
    names = set(_files(data["world_size"]))
    if "config.yaml" in data["files"]:
        names.add("config.yaml")
    if set(data["files"]) != names:
        raise ValueError("Неполный manifest.json")
    for name, expected in data["files"].items():
        if fingerprint(directory / name) != expected:
            raise ValueError(f"Повреждён файл {directory / name}")
    return data


def read_v2(directory):
    data = verify(directory)
    if data["world_size"] != world_size():
        raise ValueError(f"world_size: {data['world_size']} → {world_size()}. Верните число процессов")
    shared = torch.load(directory / "shared.pt", map_location="cpu", weights_only=False)
    state = torch.load(directory / f"rank_{rank()}.pt", map_location="cpu", weights_only=False)
    if state["rank"] != rank():
        raise ValueError("Неверный rank в снимке")
    modules = merge_state(shared, state.pop("modules"), data["scopes"])
    return dict(format_version=2, modules=modules, manifest=data, **state)
