"""Два шага каждого STANDARD_CONFIGS. Отдельно проверяем численную эквивалентность."""
import os
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector

from starling_ml import Engine, STANDARD_CONFIGS, get_config
from starling_ml.distributed import distributed_config, distributed_session, gather
from starling_ml.ops.tasks import contrastive_objective, diffusion_sample


def fixed_diffusion(clean, steps, prediction_type):
    # Одни и те же восемь пар (время, шум) разбиваем как индексы BatchSource.
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    times = torch.arange(8, device=clean.device)[rank::world] * 100
    noise = torch.linspace(-1, 1, 32, device=clean.device).reshape(8, 4)[rank::world]
    with patch("torch.randint", return_value=times), patch("torch.randn_like", return_value=noise):
        return diffusion_sample(clean, steps, prediction_type)


def run(task, device):
    cfg = get_config(task, max_steps=2, seed=91, device=device)
    world = dist.get_world_size() if dist.is_initialized() else 1
    cfg["modules"]["batch"]["params"]["batch_size"] = 8 // world
    if "validation_batch" in cfg["modules"]:
        cfg["modules"]["validation_dataset"]["params"]["kwargs"]["size"] = 5
        cfg["modules"]["validation_batch"]["params"]["batch_size"] = 2
    if world > 1:
        cfg = distributed_config(cfg, device)
    engine = Engine(cfg).setup()
    ctx = engine.context.data
    names = ["model.raw"]
    if "discriminator.raw" in ctx:
        names.append("discriminator.raw")

    def snapshot(key):
        return parameters_to_vector(ctx[key].parameters()).detach()

    initial = {key: snapshot(key) for key in names}
    with patch("starling_ml.modules.tasks.diffusion_sample", fixed_diffusion):
        engine.run()
    assert ctx["run.stop"] and ctx["run.status"] == "finished"
    assert ctx["run.step"] == ctx["optim.main.step"] == 2
    if "optimizer_d" in cfg["modules"]:
        assert ctx["optim.discriminator.step"] == 2
    result = {"loss": ctx["optim.main.loss"].detach()}
    for key in names:
        weights = snapshot(key)
        assert not torch.equal(initial[key], weights)
        result["initial." + key] = initial[key]
        result[key] = weights
    if "validation_batch" in cfg["modules"]:
        assert ctx["run.validation_index"] == 2
        for key, value in ctx.items():
            if key.startswith("metrics.validation."):
                result[key] = torch.as_tensor(value, device=device)
    for tensor in result.values():
        assert torch.isfinite(tensor).all()
        for other in gather(tensor):
            torch.testing.assert_close(tensor, other, rtol=0, atol=0)
    return {key: value.cpu() for key, value in result.items()}


def check_randomness(device):
    # Без подмены шума разные процессы должны получать независимые пары (t, ε).
    def draw():
        cfg = distributed_config(get_config("diffusion", seed=91), device)
        with Engine(cfg) as engine:
            engine.setup()
            for name in ("batch", "move_input", "noise"):
                engine.modules[name]()
            ctx = engine.context.data
            return ctx["batch.timesteps"], ctx["batch.noise_target"]

    first = draw()
    torch.testing.assert_close(first, draw(), rtol=0, atol=0)
    for value in first:
        left, right = gather(value)
        assert not torch.equal(left, right)


def check_negatives(device):
    # У локального InfoNCE четыре кандидата, при global_negatives — все восемь.
    first = (torch.arange(32, dtype=torch.float64, device=device).reshape(8, 4) + 1).requires_grad_()
    second = first.detach().flip(1).requires_grad_()
    part = slice(dist.get_rank(), None, 2)
    local = contrastive_objective(first[part], second[part]).value(distributed=True)
    inputs = first[part], second[part]
    pooled = contrastive_objective(*inputs, global_negatives=True).value(distributed=True)
    expected = contrastive_objective(first, second).value()
    torch.testing.assert_close(pooled, expected)
    assert not torch.isclose(local, expected)
    # При сравнении входов вручную учитываем усреднение градиентов параметров в DDP.
    actual = torch.autograd.grad(pooled, inputs)
    reference = torch.autograd.grad(expected, (first, second))
    for grad, full in zip(actual, reference):
        torch.testing.assert_close(grad / dist.get_world_size(), full[part])


if __name__ == "__main__":
    # Эталон вычисляем до создания группы, чтобы даже метрики оставались локальными.
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:" + os.environ.get("LOCAL_RANK", "0")
        torch.cuda.set_device(device)
    reference = {task: run(task, device) for task in STANDARD_CONFIGS}
    print("PASS: single process", len(reference))
    if "WORLD_SIZE" in os.environ:
        with distributed_session():
            assert dist.get_world_size() == 2
            for task in STANDARD_CONFIGS:
                actual = run(task, device)
                # У Bandit действия случайны, у InfoNCE по умолчанию локальные кандидаты.
                if task not in ("contrastive", "rl_bandit"):
                    torch.testing.assert_close(actual, reference[task], rtol=3e-4, atol=2e-5)
                print("PASS: distributed", task)
            check_negatives(device)
            check_randomness(device)
