"""Два процесса torchrun. Проверка обхода без операций связи внутри цикла."""
import torch
import torch.distributed as dist

from starling_ml.distributed import DistributedModel, distributed_session, gather
from starling_ml.modules.data.general import BatchSource
from starling_ml.modules.forward import Forward


def check_partition():
    rank = dist.get_rank()
    context = {}
    model = torch.nn.BatchNorm1d(2)
    wrapper = DistributedModel(context)
    wrapper.setup(model)
    forward = Forward(context)
    forward.setup(context["model.instance"], input="x", training=False)
    for size, batches in [(5, [2, 1]), (1, [1, 0])]:
        dataset = [{"id": i, "x": torch.ones(2)} for i in range(size)]
        source = BatchSource(context)
        source.setup(dataset, {"ids": "id", "x": "x"}, batch_size=2, cycle=False,
                     shuffle=False, reset_on=["validation_start"], distributed=True)
        for _ in range(2):
            model.running_mean.fill_(rank)
            wrapper.reaction("validation_start")
            source.reaction("validation_start")
            assert model.running_mean.sum() == 0
            indices = []
            count = 0
            while True:
                try:
                    source()
                except StopIteration:
                    break
                indices.extend(context["ids"].tolist())
                forward()
                count += 1
            assert indices == list(range(rank, size, 2))
            assert [int(x) for x in gather(torch.tensor(count))] == batches


if __name__ == "__main__":
    with distributed_session("gloo"):
        check_partition()
