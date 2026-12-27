"""Запуск: python examples/check_ddp.py; два Gloo ranks сравниваются с full batch."""
from datetime import timedelta
from pathlib import Path
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from starling_ml.ops.pointwise import categorical_loss_objective
from starling_ml.ops.objectives import global_sum
from starling_ml import distributed as sync


def worker(rank, rendezvous, output):
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        torch.set_num_threads(1)
        local = torch.tensor(([2, 0, 5], [1, 4, 3])[rank])
        before = local.clone()
        for _ in range(2):
            torch.testing.assert_close(global_sum(local), torch.tensor([3, 4, 8]))
            torch.testing.assert_close(local, before)
        context = {"local": local}
        module = sync.Synchronize(context)
        module.setup("local", "total")
        for _ in range(2):
            module()
            torch.testing.assert_close(context["total"], torch.tensor([3, 4, 8]))
        left, right = torch.tensor([2, 0, 5]), torch.tensor([1, 4, 3])
        torch.testing.assert_close(sync.gather(local), [left, right])
        torch.testing.assert_close(sync.broadcast(local, src=1), right)
        torch.testing.assert_close(sync.global_mean(local), (left + right) / 2)
        torch.testing.assert_close(sync.global_min(local), torch.minimum(left, right))
        torch.testing.assert_close(sync.global_max(local), torch.maximum(left, right))
        torch.testing.assert_close(sync.global_all(local), left.bool() & right.bool())
        assert sync.global_any(rank == 1) and not sync.global_all(rank == 1)
        assert sync.is_main_process() == (rank == 0)
        torch.testing.assert_close(local, before)
        # Производные процессов различаются. Backward суммы тоже должен их сложить.
        x = local.float().requires_grad_()
        y = global_sum(x)
        ((rank + 1) * y.sum()).backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 3.))
        torch.testing.assert_close(x.detach(), before.float())
        torch.manual_seed(19)
        model=torch.nn.Linear(4,3,bias=False).double()
        model=torch.nn.parallel.DistributedDataParallel(model)
        x=torch.arange(20,dtype=torch.float64).reshape(5,4)/20
        target=torch.tensor([0,1,-100,2,0])
        sl=slice(0,2) if rank==0 else slice(2,5)
        loss=categorical_loss_objective(model(x[sl]),target[sl]).value(distributed=True)
        loss.backward()
        if rank==0:torch.save(dict(loss=loss.detach(),grad=model.module.weight.grad),output)
    finally:
        dist.destroy_process_group()


def main():
    x = torch.tensor([1., 2.], requires_grad=True)
    total = global_sum(x)
    torch.testing.assert_close(total, x)
    total.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    with tempfile.TemporaryDirectory() as d:
        output=str(Path(d)/'result.pt')
        mp.spawn(worker,args=(str(Path(d)/'rendezvous'),output),nprocs=2,join=True)
        distributed=torch.load(output,weights_only=True)
    torch.manual_seed(19)
    model=torch.nn.Linear(4,3,bias=False).double()
    x=torch.arange(20,dtype=torch.float64).reshape(5,4)/20
    loss=categorical_loss_objective(model(x),torch.tensor([0,1,-100,2,0])).value();loss.backward()
    torch.testing.assert_close(distributed['loss'],loss)
    torch.testing.assert_close(distributed['grad'],model.weight.grad)
    print('PASS: 2-rank Gloo loss and gradients equal full batch with unequal valid counts')


if __name__=='__main__':main()
