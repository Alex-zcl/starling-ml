"""Файлы полного снимка. Загружайте только доверенные эксперименты."""

import hashlib
import json
import platform
from pathlib import Path
import re
from uuid import uuid4

import torch
import torch.distributed as dist
import yaml

from ..distributed import is_main_process
from .rng import capture_rng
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


def _write_parts(directory, snapshot, scopes, config):
    modules = snapshot()
    layout = scopes(modules)
    shared, local = split_state(modules, layout)
    torch.save(dict(modules=local, rank=rank(), **capture_rng()), directory / f"rank_{rank()}.pt")
    if is_main_process():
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


def save_v2(snapshot, scopes, path, step, config=None, *, experiment_id=None):
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    layout = _write_parts(directory, snapshot, scopes, config)
    if world_size() > 1:
        dist.barrier()
    if is_main_process():
        _manifest(directory, step, layout, experiment_id or uuid4().hex)
    if world_size() > 1:
        dist.barrier()
    return directory


def verify(directory):
    data = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if data.get("format_version") != 2:
        raise ValueError("Unknown checkpoint format")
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
