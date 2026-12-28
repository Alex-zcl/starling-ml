"""Checkpoint I/O вне Engine: общий state protocol и воспроизводимый RNG."""

from pathlib import Path

import torch

from .rng import capture_rng, restore_rng
from .storage import coordinated, rank, read_v2, resolve, save_v2


def save_checkpoint(engine, path):
    # Старые имена файлов сохраняют формат 0.6. Для v2 передают каталог.
    if not Path(path).suffix:
        return save_v2(engine.state_dict, engine.checkpoint_scopes, path,
                       engine.context.data.get("run.step", 0), engine.source_config)
    return save_snapshot(engine.state_dict(), path)


def save_snapshot(modules, path):
    import torch.distributed as dist

    if dist.is_initialized() and dist.get_world_size() > 1:
        raise RuntimeError("Use per-rank checkpoint paths; call save_rank_snapshot from every rank")
    return _write(modules, path)


def _write(modules, path):
    state = dict(format_version=1, modules=modules, **capture_rng())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def save_rank_snapshot(modules, path):
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    if dist.is_initialized() and dist.get_world_size() > 1 and "{rank}" not in str(path):
        raise ValueError("Per-rank checkpoint path must contain {rank}")
    return _write(modules, str(path).format(rank=rank))


def restore_experiment(path, config, restore, signal, setup=None):
    """Единый порядок для launch, прямого Engine и прежнего LoadCheckpoint."""
    from .compatibility import compatible_state

    def prepare():
        target = resolve(str(path).format(rank=rank()))
        state = read_checkpoint(target)
        return target, state, compatible_state(state, target, config)

    target, state, modules = coordinated(prepare)
    if setup is not None:
        setup()
    coordinated(lambda: restore(modules))
    step = state.get("manifest", {}).get("step")
    if step is None and isinstance(modules.get("run"), dict):
        step = modules["run"].get("run.step")
    # Обработчики видят восстановленный RNG, но не сдвигают поток обучения.
    restore_rng(state)
    signal("checkpoint_loaded", path=str(target), step=step)
    restore_rng(state)


def load_checkpoint(engine, path):
    try:
        if any(getattr(m, "restores_state", False) for m in engine.modules.values()):
            raise ValueError("Выберите либо resume, либо LoadCheckpoint")
        engine.resuming = True
        restore_experiment(path, engine.source_config, engine.load_state_dict, engine.signal, engine.setup)
    except BaseException as error:
        # Частично восстановленный экземпляр нельзя использовать повторно.
        engine._close(error)
        raise
    return engine


def read_checkpoint(path):
    # Full training state содержит Python RNG: загружать только доверенные локальные файлы.
    path = resolve(path)
    if path.is_dir():
        return read_v2(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format_version") != 1:
        raise ValueError("Unknown checkpoint format")
    return state
