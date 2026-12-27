"""python examples/check_cuda.py 0 1 — привязка, AMP и неравная валидация."""
import sys

import torch
import torch.distributed as dist

from starling_ml import Module, compose, get_config, launch, module_fragment
from starling_ml.distributed import gather


class CheckDevice(Module):
    def setup(self, devices):
        self.devices = devices

    def reaction(self, signal, source=None, **data):
        if signal != "run_end":
            return
        rank = dist.get_rank() if dist.is_initialized() else 0
        device = self.devices[rank]
        assert torch.cuda.current_device() == device
        assert self.context["batch.input"].device.index == device
        model = self.context["model.raw"]
        assert next(model.parameters()).device.index == device
        assert self.context["run.step"] == 2 and self.context["run.validation_index"] == 2
        loss = torch.tensor(self.context["metrics.validation.loss"], device=f"cuda:{device}")
        assert torch.isfinite(loss)
        if len(self.devices) > 1:
            assert dist.get_backend() == "nccl" and dist.get_world_size() == len(self.devices)
            for copy in gather(loss):
                torch.testing.assert_close(copy, loss)
            weights = torch.nn.utils.parameters_to_vector(model.parameters())
            for copy in gather(weights):
                torch.testing.assert_close(copy, weights, rtol=0, atol=0)


if __name__ == "__main__":
    selected = [int(x) for x in sys.argv[1:]] or [0, 1]
    if len(selected) != 2 or not dist.is_nccl_available():
        raise SystemExit("Для проверки нужны два индекса CUDA и поддержка NCCL")
    for devices, size in ((selected[:1], 5), (selected, 5), (selected, 1)):
        cfg = get_config("segmentation_validation", max_steps=2)
        cfg["modules"]["validation_dataset"]["params"]["kwargs"]["size"] = size
        cfg["modules"]["validation_batch"]["params"]["batch_size"] = 2
        cfg["modules"]["forward"]["params"]["autocast"] = True
        cfg["modules"]["optimizer"]["params"].update(amp=True, fail_on_nonfinite=False)
        audit = module_fragment(
            "audit", "__main__.CheckDevice", {"devices": devices},
            {"reads": ["model.raw", "batch.input", "run.step", "run.validation_index",
                       "metrics.validation.loss"]},
        )
        launch(compose(cfg, audit), devices=devices)
        print("PASS: devices", devices, "validation size", size)
