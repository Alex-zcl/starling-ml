"""Небольшие runtime-операции над объектами и градиентами."""

import importlib
from collections.abc import Mapping
import torch
from ...core.module import Module


def tree_to(value, device, dtype=None):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype if value.is_floating_point() else None)
    if isinstance(value, Mapping):
        return {k: tree_to(v, device, dtype) for k, v in value.items()}
    if isinstance(value, list):
        return [tree_to(v, device, dtype) for v in value]
    if isinstance(value, tuple):
        return tuple(tree_to(v, device, dtype) for v in value)
    return value


class MoveToDevice(Module):
    def setup(self, input, output=None, device="cpu", dtype=None):
        self.input, self.output, self.device = input, output or input, device
        self.dtype = getattr(torch, dtype) if dtype else None

    def __call__(self):
        self.context[self.output] = tree_to(self.context[self.input], self.device, self.dtype)


class ModelToDevice(Module):
    def setup(self, model, device="cpu", dtype=None):
        model.to(device=device, dtype=getattr(torch, dtype) if dtype else None)


def load_weights(module, model, pretrained):
    """Файл ModelSaver содержит только state_dict сети, без состояния эксперимента."""
    if pretrained is not None and not getattr(module, "resuming", False):
        weights = torch.load(pretrained, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
    return model


class ObjectFactory(Module):
    """Один прозрачный factory для пользовательских моделей/datasets/optimizers."""

    def setup(self, factory, output, args=None, kwargs=None, pretrained=None):
        module, name = factory.rsplit(".", 1)
        obj = getattr(importlib.import_module(module), name)(
            *(args or []), **(kwargs or {})
        )
        self.context[output] = load_weights(self, obj, pretrained)


class Select(Module):
    def setup(self, input, output, path):
        self.input, self.output, self.path = input, output, path

    def __call__(self):
        value = self.context[self.input]
        for key in self.path:
            value = value[key] if isinstance(value, (dict, list, tuple)) else getattr(value, key)
        self.context[self.output] = value


class Detach(Module):
    def setup(self, input, output):
        self.input, self.output = input, output

    def __call__(self):
        self.context[self.output] = self.context[self.input].detach()


class ModelMode(Module):
    def setup(self, model, training=None, requires_grad=None):
        self.model, self.training, self.requires_grad = model, training, requires_grad

    def __call__(self):
        if self.training is not None:
            self.model.train(self.training)
        if self.requires_grad is not None:
            for p in self.model.parameters():
                p.requires_grad_(self.requires_grad)


class ZeroGrad(Module):
    def setup(self, optimizer):
        self.optimizer = optimizer

    def __call__(self):
        self.optimizer.zero_grad(set_to_none=True)


class Backward(Module):
    def setup(self, loss, retain_graph=False):
        self.loss, self.retain_graph = loss, retain_graph

    def __call__(self):
        self.context[self.loss].backward(retain_graph=self.retain_graph)


class OptimizerStep(Module):
    def setup(self, optimizer):
        self.optimizer = optimizer

    def __call__(self):
        self.optimizer.step()


class TensorTransform(Module):
    """Явные layout/shape-преобразования для tokens, features и mask channels."""

    def setup(self, input, output, operation, **options):
        self.input, self.output, self.operation, self.options = input, output, operation, options

    def __call__(self):
        x = self.context[self.input]
        p = self.options
        if self.operation == "movedim":
            x = x.movedim(p["source"], p["destination"])
        elif self.operation == "reshape":
            x = x.reshape(*p["shape"])
        elif self.operation == "unsqueeze":
            x = x.unsqueeze(p["dim"])
        elif self.operation == "squeeze":
            x = x.squeeze(p.get("dim", 1))
        else:
            raise ValueError("Unknown tensor transform")
        self.context[self.output] = x


class Seed(Module):
    """Общая инициализация моделей, независимая случайность при обучении."""

    def setup(self, seed=42):
        self.seed = seed
        self.restored = False
        self._seed(seed)

    def ready(self):
        import torch.distributed as dist

        # Все фабрики уже созданы. У BatchSource свой генератор общей перестановки.
        if not self.restored and dist.is_initialized() and dist.get_world_size() > 1:
            self._seed((self.seed + 1 + dist.get_rank()) % 2**32)

    def load_state_dict(self, state):
        # LoadCheckpoint может восстановить RNG до нашего ready().
        self.restored = True

    @staticmethod
    def _seed(seed):
        import random

        random.seed(seed)
        torch.manual_seed(seed)
        try:
            import numpy as np

            np.random.seed(seed)
        except ImportError:
            pass


class PrepareModel(Module):
    """Выходная ссылка гарантирует device placement до создания optimizer."""

    def setup(self, model, output="model.instance", device="cpu", save_weights=None, pretrained=None):
        # Если сеть пришла по ссылке, её уже сохраняет исходная фабрика.
        ref = getattr(self, "_params", {}).get("model")
        owned = not (isinstance(ref, str) and ref.startswith("$ctx:"))
        self.save_weights = owned if save_weights is None else save_weights
        self.context[output] = load_weights(self, model, pretrained).to(device)

    def state_dict(self):
        # При DDP ссылка на размещённую модель указывает на объект исходной фабрики.
        return super().state_dict() if self.save_weights else {}


class AddNoise(Module):
    """Простая аугментация второй view в contrastive smoke recipe."""

    def setup(self, input, output, scale=0.1):
        self.input, self.output, self.scale = input, output, scale

    def __call__(self):
        value = self.context[self.input]
        self.context[self.output] = value + torch.randn_like(value) * self.scale
