"""Map-style datasets и сохраняемый batch cursor для прозрачного resume."""

import torch
from torch.utils.data import default_collate
from ...core.module import Module
from ...core.validation import count
from ...distributed import global_any
from .loader import publish_batch


class BatchSource(Module):
    def setup(
        self,
        dataset,
        outputs,
        batch_size=4,
        shuffle=True,
        seed=42,
        cycle=True,
        drop_last=False,
        reset_on=None,
        distributed=False,
        collate_fn=None,
        pre_sharded=False,
        dataset_id=None,
    ):
        self.dataset, self.outputs = dataset, outputs
        self.dataset_id = dataset_id if dataset_id is not None else getattr(dataset, "dataset_id", None)
        if isinstance(collate_fn, str):
            import importlib

            path, name = collate_fn.rsplit(".", 1)
            collate_fn = getattr(importlib.import_module(path), name)
        self.collate_fn = collate_fn or default_collate
        self.batch_size = count(batch_size, minimum=1)
        self.shuffle = shuffle
        self.cycle = cycle
        self.drop_last = drop_last
        if pre_sharded and (distributed or cycle or drop_last):
            raise ValueError("Для pre_sharded нужен конечный обход без повторного разбиения и drop_last")
        self.generator = torch.Generator().manual_seed(seed)
        self.reset_on = set(reset_on or [])
        self.epoch = 0
        self.cursor = 0
        self.distributed = distributed
        self.rank = 0
        self.world = 1
        if distributed or pre_sharded:
            import torch.distributed as dist

            if not dist.is_initialized():
                raise RuntimeError("Distributed BatchSource needs initialized process group")
            self.rank, self.world = dist.get_rank(), dist.get_world_size()
        # У готовых частей проверяем наличие данных один раз на всех процессах.
        has_data = len(dataset) > 0
        if pre_sharded:
            has_data = global_any(has_data)
        if not has_data:
            raise ValueError("Nonempty dataset and positive batch_size required")
        self._new_order()

    def _new_order(self):
        n = len(self.dataset)
        order = (
            torch.randperm(n, generator=self.generator).tolist() if self.shuffle else list(range(n))
        )
        if self.distributed:
            # Не дублируем samples ради padding: train ranks получают одинаковую длину.
            if self.cycle:
                order = order[: len(order) // self.world * self.world]
            order = order[self.rank :: self.world]
        self.order = order
        self.cursor = 0
        # На конечном обходе пустой rank сразу вернёт StopIteration.
        if not self.cycle and not order:
            return
        if not order or (self.drop_last and len(order) < self.batch_size):
            raise ValueError("Rank has no usable batch")

    def __call__(self):
        end = min(self.cursor + self.batch_size, len(self.order))
        if self.cursor >= len(self.order) or (
            self.drop_last and end - self.cursor < self.batch_size
        ):
            if not self.cycle:
                raise StopIteration
            self.epoch += 1
            self._new_order()
            end = min(self.batch_size, len(self.order))
        records = [self.dataset[i] for i in self.order[self.cursor : end]]
        # Ragged boxes/tokens требуют custom collate: объект callable можно передать dataset wrapper-ом.
        batch = self.collate_fn(records)
        publish_batch(self.context, self.outputs, batch)
        # При ошибке collate или публикации не пропускаем примеры.
        self.cursor = end

    def reaction(self, signal, source=None, **payload):
        if signal in self.reset_on:
            self._new_order()

    def state_dict(self):
        return dict(
            order=self.order,
            cursor=self.cursor,
            epoch=self.epoch,
            rng=self.generator.get_state(),
            dataset_length=len(self.dataset),
            dataset_id=self.dataset_id,
            rank=self.rank,
            world=self.world,
            distributed=self.distributed,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
            cycle=self.cycle,
        )

    def _legacy_validation(self, state):
        # В 0.5 каждый процесс проходил всю валидацию. Только на границе
        # такого обхода можно безопасно заменить полный порядок локальной частью.
        size = len(self.dataset)
        return (
            self.name == "validation_batch" and self.distributed and self.world > 1
            and not self.cycle and not self.shuffle and not self.drop_last
            and "validation_start" in self.reset_on and "distributed" not in state
            and state["world"] == 1 and state["rank"] == 0
            and state["dataset_length"] == size and state["cursor"] in (0, size)
            and len(state["order"]) == size
            and all(i == index for i, index in enumerate(state["order"]))
        )

    def load_state_dict(self, state):
        if "dataset_id" in state and state["dataset_id"] != self.dataset_id:
            raise ValueError(f"dataset_id: {state['dataset_id']!r} → {self.dataset_id!r}. Верните исходные данные")
        if state.get("dataset_id") is None:
            import warnings

            warnings.warn("Без dataset_id проверяются лишь длина и параметры разбиения данных")
        if self._legacy_validation(state):
            order = state["order"][self.rank :: self.world]
            state = dict(state, rank=self.rank, world=self.world, order=order,
                         cursor=len(order) if state["cursor"] else 0)
        if (state["dataset_length"], state["rank"], state["world"]) != (
            len(self.dataset),
            self.rank,
            self.world,
        ):
            raise ValueError("Resume requires same dataset length/rank/world size")
        # Старые файлы не содержат параметров разбиения. Для новых исключаем тихую смену батчей.
        for key in ("batch_size", "shuffle", "drop_last", "cycle", "distributed"):
            if key in state and state[key] != getattr(self, key):
                raise ValueError(f"BatchSource: при resume изменён параметр {key}")
        self.order = state["order"]
        self.cursor = state["cursor"]
        self.epoch = state["epoch"]
        self.generator.set_state(state["rng"])


class SyntheticDataset:
    """Конечный deterministic dataset только для executable recipes и тестов."""

    def __init__(
        self,
        task="segmentation",
        size=32,
        classes=3,
        seed=42,
        features=4,
        spatial=(8, 8),
        sequence_length=8,
        vocabulary=16,
        split="train",
    ):
        if split not in {"train", "validation"}:
            raise ValueError("split must be train or validation")
        self.dataset_id = (task, size, classes, seed, features, tuple(spatial),
                           sequence_length, vocabulary, split)
        g = torch.Generator().manual_seed(seed + int(split == "validation"))
        self.records = []
        for i in range(size):
            if task in {"segmentation", "multilabel", "segmentation3d"}:
                x = torch.randn((1, *spatial), generator=g)
                if task == "multilabel":
                    y = torch.stack([(x[0] > -0.5 + c * 0.5).float() for c in range(classes)])
                else:
                    y = ((x[0] + 2) * classes / 4).long().clamp(0, classes - 1)
            elif task == "classification":
                x = torch.randn(features, generator=g)
                # Разбиваем признак на classes интервалов, включая третий класс.
                y = ((x.mean() + 1) * classes / 2).long().clamp(0, classes - 1)
            elif task == "regression":
                x = torch.randn(features, generator=g)
                y = x.sum().reshape(1)
            elif task == "language_model":
                x = torch.randint(vocabulary, (sequence_length,), generator=g)
                y = torch.roll(x, -1)
                # У последнего токена нет продолжения. CrossEntropy пропускает эту позицию.
                y[-1] = -100
            elif task in {"diffusion", "contrastive", "distillation", "gan"}:
                x = torch.randn(features, generator=g)
                y = x.clone()
            else:
                raise ValueError(f"Unknown synthetic task {task}")
            self.records.append(dict(input=x, target=y, study_id=str(i)))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


class DetectionDataset:
    """Разное число объектов, включая пустые изображения, проверяет ragged collate."""

    def __init__(self, size=12, seed=42, masks=False):
        self.dataset_id = ("detection", size, seed, masks)
        generator = torch.Generator().manual_seed(seed)
        self.records = []
        for i in range(size):
            count = i % 3
            target = dict(
                labels=torch.arange(count) % 2,
                boxes=torch.tensor([[0.1, 0.1, 0.4, 0.5], [0.5, 0.4, 0.9, 0.9]])[:count],
            )
            if masks:
                target["masks"] = torch.zeros(count, 4, 4)
                target["masks"][:, 1:3, 1:3] = 1
            self.records.append(dict(input=torch.randn(4, generator=generator), target=target))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


def detection_collate(records):
    """Только input имеет общую форму; targets остаются списком отдельных объектов."""
    return dict(
        input=torch.stack([r["input"] for r in records]), target=[r["target"] for r in records]
    )
