"""DDP запускается снаружи Engine; один и тот же config работает на каждом rank.

Операции принимают плотные тензоры одинаковой формы и dtype на устройстве
своего процесса (CPU для Gloo, CUDA для NCCL). Числовые редукции поэлементны,
входы не меняются. Для целых mean даёт вещественный тензор. Только sum и mean
сохраняют граф. Все участники вызывают операции в одном порядке, в том числе
backward. Без группы действует тот же контракт для одного участника.
"""

from contextlib import contextmanager
from datetime import timedelta
import inspect
import os
import torch
import torch.distributed as dist
from .core.module import Module

from .ops.objectives import global_sum


def _active():
    return dist.is_available() and dist.is_initialized()


def is_main_process():
    """Общий журнал ведёт один процесс, даже если обучение распределено."""
    return not _active() or dist.get_rank() == 0


def global_mean(value):
    """Поэлементное среднее по процессам с поддержкой autograd."""
    return global_sum(value) / (dist.get_world_size() if _active() else 1)


def _reduce(value, op):
    result = value.detach().contiguous().clone()
    if _active():
        dist.all_reduce(result, op=op)
    return result


def global_min(value):
    """Поэлементный минимум без графа градиентов."""
    return _reduce(value, dist.ReduceOp.MIN)


def global_max(value):
    """Поэлементный максимум без графа градиентов."""
    return _reduce(value, dist.ReduceOp.MAX)


def collective_device():
    """Устройство для счётчиков и флагов, у которых нет входного тензора."""
    return "cuda" if _active() and dist.get_backend() == "nccl" else "cpu"


def _flags(value, op):
    if isinstance(value, bool):
        if not _active():
            return value
        return bool(_reduce(torch.tensor(value, device=collective_device()), op))
    return _reduce(value.bool(), op)


def global_any(value):
    """Логическое ИЛИ для bool либо поэлементно для тензора."""
    return _flags(value, dist.ReduceOp.MAX)


def global_all(value):
    """Логическое И для bool либо поэлементно для тензора."""
    return _flags(value, dist.ReduceOp.MIN)


def broadcast(value, src=0):
    """Копия тензора процесса src на каждом процессе, без графа."""
    if type(src) is not int or not 0 <= src < (dist.get_world_size() if _active() else 1):
        raise ValueError(f"Недоступный источник broadcast: {src}")
    result = value.detach().contiguous().clone()
    if _active():
        dist.broadcast(result, src)
    return result


def gather(value):
    """Список тензоров в порядке rank на каждом процессе, без графа."""
    value = value.detach().contiguous()
    if not _active():
        return [value.clone()]
    result = [torch.empty_like(value) for _ in range(dist.get_world_size())]
    dist.all_gather(result, value)
    return result


class Synchronize(Module):
    """Применяет общую операцию к текущему локальному накопителю."""

    operations = dict(
        sum=global_sum, mean=global_mean, min=global_min, max=global_max,
        any=global_any, all=global_all, broadcast=broadcast, gather=gather,
    )

    @classmethod
    def validate(cls, input, output, operation="sum", src=0):
        # Эту проверку можно выполнить до создания группы и чтения накопителя.
        for key in (input, output):
            if not isinstance(key, str) or not key or key.startswith("$"):
                raise ValueError("Для input и output нужны имена ключей контекста")
        if input == output:
            raise ValueError("Для результата нужен отдельный ключ")
        if not isinstance(operation, str) or operation not in cls.operations:
            raise ValueError(f"Неизвестная операция синхронизации: {operation}")
        if operation == "broadcast" and (type(src) is not int or src < 0):
            raise ValueError("Для broadcast нужен целый неотрицательный src")

    def setup(self, input, output, operation="sum", src=0):
        self.validate(input, output, operation, src)
        self.input, self.output = input, output
        self.operation = self.operations[operation]
        self.options = {"src": src} if operation == "broadcast" else {}

    def __call__(self):
        self.context[self.output] = self.operation(self.context[self.input], **self.options)


@contextmanager
def distributed_session(backend=None, timeout_seconds=120, *, device=None, **init):
    """Используйте внутри torchrun; владение process group ограничено контекстом."""
    owned = not dist.is_initialized()
    try:
        if owned:
            backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
            if backend == "nccl":
                if device is None:
                    device = int(os.environ.get("LOCAL_RANK", 0))
                torch.cuda.set_device(device)
            dist.init_process_group(backend, timeout=timedelta(seconds=timeout_seconds), **init)
        rank = dist.get_rank()
        try:
            yield rank
        except BaseException as error:
            if hasattr(error, "add_note"):
                error.add_note(f"Starling ML: rank={rank}")
            raise
    finally:
        # При аварии сосед уже мог завершиться. Барьер здесь недопустим.
        if owned and dist.is_initialized():
            dist.destroy_process_group()


class DistributedModel(Module):
    """Обёртка после device placement, до optimizer; raw model остаётся владельцем weights."""

    def setup(self, model, output="model.instance", find_unused_parameters=False):
        if not dist.is_initialized():
            raise RuntimeError("Initialize distributed_session before Engine.setup")
        self.model = model
        device = next(model.parameters()).device
        ids = [device.index] if device.type == "cuda" else None
        # У разных версий PyTorch разные имена флага. Внутри неравного
        # обхода валидации не должно быть обмена буферами на каждом forward.
        ddp = torch.nn.parallel.DistributedDataParallel
        params = inspect.signature(ddp).parameters
        flag = "forward_sync_buffers" if "forward_sync_buffers" in params else "broadcast_buffers"
        self.context[output] = ddp(
            model,
            device_ids=ids,
            find_unused_parameters=find_unused_parameters,
            **{flag: False},
        )

    @torch.no_grad()
    def reaction(self, signal, source=None, **payload):
        if signal == "validation_start":
            # Переносим, например, статистики BatchNorm один раз до неравного обхода.
            for buffer in self.model.buffers():
                dist.broadcast(buffer, src=0)

    def state_dict(self):
        # Weights сохраняет исходный factory: дублирование DDP prefix не требуется.
        return {}


def distributed_config(config, device=None):
    """Явно адаптирует standard recipe; исходный словарь остаётся неизменным."""
    from copy import deepcopy
    from .core.engine import Engine
    from .modules.data.general import BatchSource
    from .modules.processing.runtime import PrepareModel

    result = deepcopy(config)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    result["constants"]["device"] = device or (
        f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    )
    modules, contracts = result["modules"], result["contracts"]
    classes = {name: Engine._import(spec["class"]) for name, spec in modules.items()}
    # Наследники сохраняют связь с сетью даже при смене имени класса.
    trained = set()
    for name, cls in classes.items():
        arg = getattr(cls, "ddp_model_arg", None)
        if arg is None:
            if name in ("optimizer", "optimizer_d"):
                raise ValueError(f"{name}: укажите ddp_model_arg у класса оптимизатора")
            continue
        ref = modules[name].get("params", {}).get(arg)
        if not isinstance(ref, str) or not ref.startswith("$ctx:"):
            raise ValueError(f"{name}: для DDP нужна ссылка $ctx: в параметре {arg}")
        trained.add(ref[5:])

    if not trained and any(issubclass(cls, PrepareModel) for cls in classes.values()):
        raise ValueError("Для обучения с DDP укажите ddp_model_arg у класса оптимизатора")

    # Обёртка сохраняет публичный ключ сети. Teacher без оптимизатора не трогаем.
    for name, cls in classes.items():
        if not issubclass(cls, PrepareModel):
            continue
        spec = modules[name]
        output = spec["params"].get("output", "model.instance")
        if output not in trained:
            continue
        trained.remove(output)
        placed = output.removesuffix(".instance") + ".placed"
        wrapper = "ddp" if name == "device" else name + "_ddp"
        if wrapper in modules:
            raise ValueError(f"Модуль {wrapper} уже существует")
        spec["params"]["output"] = placed
        if str(spec["params"]["model"]).startswith("$ctx:"):
            spec["params"]["save_weights"] = False
        contracts[name]["creates"] = [placed]
        modules[wrapper] = {
            "class": "starling_ml.distributed.DistributedModel",
            "params": dict(model="$ctx:" + placed, output=output),
        }
        contracts[wrapper] = dict(reads=[placed], mutates=[placed], creates=[output])
    if trained:
        raise ValueError(f"Для DDP нужен выход PrepareModel: {sorted(trained)}")

    # Внешний DataLoader отвечает за свой sampler. Явное False оставляет
    # предварительно разбитый dataset без второго разбиения.
    for name in ("batch", "validation_batch"):
        source = result["modules"].get(name)
        if source and issubclass(classes[name], BatchSource):
            params = source["params"]
            params.setdefault("distributed", not params.get("pre_sharded", False))
            if name == "validation_batch":
                if params.get("drop_last"):
                    raise ValueError("Для точной валидации требуется drop_last=False")
                if params["distributed"] is False:
                    params["pre_sharded"] = True
    return result
