"""Независимые эксперименты в spawn-процессах; DDP — отдельный механизм."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import multiprocessing
from pathlib import Path


def _run_one(item):
    index, config, output_root = item
    import torch
    from . import Engine, save_config
    from .checkpoint import save_checkpoint
    torch.set_num_threads(1)
    directory = Path(output_root).resolve() / f"experiment_{index:03d}"
    directory.mkdir(parents=True, exist_ok=False)
    # Отдельный cwd также изолирует относительные outputs модулей.
    import os
    os.chdir(directory)
    save_config(config, directory / "config.yaml")
    engine = Engine(config).run()
    save_checkpoint(engine, directory / "checkpoint.pt")
    return dict(index=index, directory=str(directory), step=engine.context.data.get("run.step"))


def run_experiments(configs, output_root, max_workers=2):
    """Каждый config задаёт свой seed/device; вызывайте под __main__ guard."""
    configs = [deepcopy(config) for config in configs]
    output_root = str(Path(output_root).resolve())
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_run_one, [(i, cfg, output_root) for i, cfg in enumerate(configs)]))


def _device(config, devices, local_rank, world, external):
    import torch

    configured = torch.device(config["constants"].get("device", "cpu"))
    if devices is not None:
        if len(devices) != world or not devices or len(set(devices)) != world:
            raise ValueError("Нужен один уникальный GPU на каждый процесс")
        if any(type(i) is not int or not 0 <= i < torch.cuda.device_count() for i in devices):
            raise ValueError("Недоступный GPU в devices")
        if configured.type not in ("cpu", "cuda") or (
            configured.type == "cuda" and configured.index is not None
            and devices != [configured.index]
        ):
            raise ValueError("Конфликт constants.device и devices")
        return f"cuda:{devices[local_rank]}"

    if configured.type == "cpu" and not (external and torch.cuda.is_available()):
        return "cpu"
    if configured.type not in ("cuda", "cpu"):
        if world > 1:
            raise ValueError("DDP поддерживает CPU и CUDA")
        return str(configured)
    if world > 1 and configured.index is not None:
        raise ValueError("Для нескольких процессов задайте список devices или device='cuda'")
    index = local_rank if configured.index is None else configured.index
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"Недоступный GPU: {index}")
    return f"cuda:{index}"


def _train(config, device, distributed, resume=None, **init):
    import torch
    from .core.engine import Engine
    from .distributed import distributed_config, distributed_session

    def run(local):
        engine = Engine(local)
        engine.source_config = config
        if resume is not None:
            from .checkpoint import load_checkpoint

            load_checkpoint(engine, resume)
        return engine.run()

    gpu = device.startswith("cuda:")
    if gpu:
        torch.cuda.set_device(device)
    if not distributed:
        local = deepcopy(config)
        local["constants"]["device"] = device
        return run(local)

    backend = "nccl" if gpu else "gloo"
    with distributed_session(backend, device=device, **init):
        return run(distributed_config(config, device=device))


def _worker(rank, config, devices, rendezvous, resume=None):
    _train(config, f"cuda:{devices[rank]}", True, resume=resume, rank=rank,
           world_size=len(devices), init_method=rendezvous)


def launch(config=None, devices=None, *, resume=None):
    """Запускает копию конфига локально или внутри torchrun на одной машине.

    devices — индексы видимых GPU в порядке LOCAL_RANK. Возвращает Engine
    текущего процесса, а при создании дочерних процессов — None.
    """
    import os
    from tempfile import TemporaryDirectory
    import torch.distributed as dist
    import torch.multiprocessing as mp

    from .core.config import read_config

    if config is None:
        if resume is None:
            raise ValueError("Нужен config или resume")
        from .checkpoint.compatibility import saved_config

        config = saved_config(resume)
    else:
        config = read_config(config)
    options = {} if resume is None else {"resume": resume}
    devices = None if devices is None else list(devices)
    active = dist.is_initialized()
    external = active or "WORLD_SIZE" in os.environ or "RANK" in os.environ
    if external:
        if not active and not {"RANK", "WORLD_SIZE"} <= os.environ.keys():
            raise ValueError("Для torchrun нужны RANK и WORLD_SIZE")
        world = dist.get_world_size() if active else int(os.environ["WORLD_SIZE"])
        rank = dist.get_rank() if active else int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if not (0 <= rank < world and 0 <= local_rank < world):
            raise ValueError("Некорректный rank")
        if int(os.environ.get("LOCAL_WORLD_SIZE", world)) != world:
            raise ValueError("Поддерживается запуск на одной машине")
        # Уже созданную CPU-группу сохраняем и на машине с доступными GPU.
        auto_cuda = not active or dist.get_backend() == "nccl"
        device = _device(config, devices, local_rank, world, auto_cuda)
        if active and (dist.get_backend() == "nccl") != device.startswith("cuda:"):
            raise ValueError("Устройство не соответствует активной группе")
        return _train(config, device, True, **options)

    world = len(devices) if devices is not None else 1
    device = _device(config, devices, 0, world, False)
    if world == 1:
        return _train(config, device, False, **options)
    # Отдельный rendezvous без выбора свободного порта и правки окружения родителя.
    with TemporaryDirectory() as directory:
        url = (Path(directory) / "store").as_uri()
        mp.spawn(_worker, args=(config, devices, url, resume), nprocs=world, join=True)
