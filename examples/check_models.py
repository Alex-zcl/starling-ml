"""GAN, два выхода, накопление и согласованный пропуск шага AMP."""
from contextlib import nullcontext
import os

import torch
import torch.distributed as dist
from torch import nn

from starling_ml import Engine, get_config
from starling_ml.distributed import distributed_config, distributed_session, gather
from starling_ml.modules.forward import Forward
from starling_ml.modules.optimization import OptimizationManager


def check_replicas(model, before):
    changed = False
    for p, original in zip(model.parameters(), before, strict=True):
        changed |= not torch.equal(p, original)
        for copy in gather(p):
            torch.testing.assert_close(p, copy)
    assert changed


class CustomOptimizer(OptimizationManager):
    pass


def check_gan(device):
    cfg = get_config("gan", max_steps=2, device=device)
    cfg["modules"]["optimizer_d"]["class"] = "__main__.CustomOptimizer"
    if dist.is_initialized():
        cfg = distributed_config(cfg, device)
    engine = Engine(cfg).setup()
    ctx = engine.context.data
    generator, discriminator = ctx["model.raw"], ctx["discriminator.raw"]
    if dist.is_initialized():
        assert isinstance(ctx["discriminator.instance"], nn.parallel.DistributedDataParallel)
    events = []

    def step(name):
        def record(*args):
            events.append(name)
            if name == "D":
                assert not ctx["model.detached"].requires_grad
                assert all(p.grad is None for p in generator.parameters())
            else:
                assert all(p.grad is None for p in discriminator.parameters())
        return record

    ctx["optim.discriminator.optimizer"].register_step_post_hook(step("D"))
    ctx["optim.main.optimizer"].register_step_post_hook(step("G"))
    models = (generator, discriminator)
    before = [[p.detach().clone() for p in m.parameters()] for m in models]
    engine.run()
    assert events == ["D", "G", "D", "G"]
    assert ctx["optim.main.step"] == ctx["optim.discriminator.step"] == 2
    for model, original in zip(models, before, strict=True):
        check_replicas(model, original)


class TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.fixed = nn.Linear(2, 2).requires_grad_(False)
        self.left = nn.Linear(2, 1)
        self.right = nn.Linear(2, 1)

    def forward(self, x):
        x = self.fixed(x)
        return self.left(x), self.right(x)


def check_heads(device, rank, mode):
    torch.manual_seed(7)
    model = TwoHeads().to(device)
    before = [p.detach().clone() for p in model.parameters()]
    raw = model
    if dist.is_initialized():
        model = nn.parallel.DistributedDataParallel(model, broadcast_buffers=False)
    ctx = {"count": 2}
    forward = Forward(ctx)
    forward.setup(model, input="x", outputs={"left": 0, "right": 1})
    manager = OptimizationManager(ctx)
    manager._emit = lambda *a, **k: None
    manager.setup(model, accumulation=2, accumulation_mode=mode, normalizer="count",
                  parameter_groups=[{"names": ["left.weight", "left.bias"]},
                                    {"names": ["right.weight", "right.bias"]}])
    for i in range(4):
        ctx["x"] = torch.ones(2, 2, device=device) * (rank + i + 1)
        forward()
        ctx["train.loss"] = (ctx["left"].square() + ctx["right"].square()).mean()
        manager()
        assert ctx["optim.main.step"] == (i + 1) // 2
    check_replicas(raw, before)
    assert torch.equal(raw.fixed.weight, before[0])
    assert not torch.equal(raw.left.weight, before[2])
    assert not torch.equal(raw.right.weight, before[4])


def check_overflow(device, rank):
    # Локальный hook без DDP проверяет именно согласование решения оптимизатора.
    torch.manual_seed(11)
    model = nn.Linear(2, 1).to(device)
    ctx = {"count": 1}
    manager = OptimizationManager(ctx)
    manager._emit = lambda *a, **k: None
    manager.setup(model, amp=True, normalizer="count", fail_on_nonfinite=False)
    manager.scaler.set_growth_interval(2)

    def update():
        with torch.autocast(device_type=torch.device(device).type):
            ctx["train.loss"] = model(torch.ones(1, 2, device=device)).float().mean() / 16
        manager()

    update()
    before = [p.detach().clone() for p in model.parameters()]
    scale = manager.scaler.get_scale()
    if rank == 0:
        hook = model.weight.register_hook(lambda grad: torch.full_like(grad, torch.inf))
    update()
    if rank == 0:
        hook.remove()
    assert ctx["optim.main.skipped"] and not ctx["optim.main.did_step"]
    assert ctx["optim.main.step"] == 1 and torch.equal(before[0], model.weight)
    assert manager.scaler.get_scale() == scale * manager.scaler.get_backoff_factor()
    update()
    assert ctx["optim.main.step"] == 2
    assert manager.scaler.get_scale() == scale * manager.scaler.get_backoff_factor()
    check_replicas(model, before)


if __name__ == "__main__":
    with distributed_session() if "WORLD_SIZE" in os.environ else nullcontext(0) as rank:
        device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        check_gan(device)
        for mode in ("exact", "micro_mean"):
            check_heads(device, rank, mode)
        check_overflow(device, rank)
        print("PASS: GAN, multiple outputs, accumulation, AMP")
