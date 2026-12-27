import unittest

import torch

from starling_ml import Module, analyze_config, get_config
from starling_ml.distributed import distributed_config
from starling_ml.modules.data.general import BatchSource
from starling_ml.modules.optimization import OptimizationManager
from starling_ml.modules.processing.runtime import PrepareModel


class CustomOptimizer(OptimizationManager):
    pass


class CustomDevice(PrepareModel):
    pass


class CustomBatch(BatchSource):
    pass


class OtherOptimizer(Module):
    ddp_model_arg = "network"

    def setup(self, network):
        self.model = network


class MultipleModels(unittest.TestCase):
    def test_inherited_modules(self):
        cfg = get_config("segmentation_validation")
        for name, cls in (("optimizer", CustomOptimizer), ("device", CustomDevice),
                          ("batch", CustomBatch), ("validation_batch", CustomBatch)):
            cfg["modules"][name]["class"] = __name__ + "." + cls.__name__
        result = distributed_config(cfg)
        self.assertIn("ddp", result["modules"])
        self.assertTrue(analyze_config(result).ok)
        for name in ("batch", "validation_batch"):
            self.assertTrue(result["modules"][name]["params"]["distributed"])
        self.assertNotIn("ddp", cfg["modules"])

    def test_optimizer_must_identify_a_prepared_model(self):
        cfg = get_config("gan")
        opt = cfg["modules"]["optimizer_d"]
        opt["class"] = "starling_ml.core.module.Module"
        with self.assertRaisesRegex(ValueError, "optimizer_d"):
            distributed_config(cfg)
        opt["class"] = __name__ + ".OtherOptimizer"
        opt["params"] = {"network": "$ctx:discriminator.raw"}
        with self.assertRaisesRegex(ValueError, "discriminator.raw"):
            distributed_config(cfg)
        opt["params"]["network"] = "$ctx:discriminator.instance"
        self.assertIn("discriminator_device_ddp", distributed_config(cfg)["modules"])

    def test_unknown_optimizer_cannot_leave_all_models_local(self):
        cfg = get_config("classification")
        cfg["modules"]["custom"] = cfg["modules"].pop("optimizer")
        cfg["modules"]["custom"]["class"] = "starling_ml.core.module.Module"
        cfg["contracts"]["custom"] = cfg["contracts"].pop("optimizer")
        with self.assertRaisesRegex(ValueError, "ddp_model_arg"):
            distributed_config(cfg)

    def test_ddp_owners(self):
        config = distributed_config(get_config("gan"), device="cpu")
        report = analyze_config(config)
        self.assertTrue(report.ok, str(report))
        for model, optimizer in (("model", "optimizer"), ("discriminator", "optimizer_d")):
            key = model + ".instance"
            name = next(n for n, c in config["contracts"].items() if key in c.get("creates", []))
            self.assertTrue(config["modules"][name]["class"].endswith(".DistributedModel"))
            self.assertLess(report.setup_order.index(name), report.setup_order.index(optimizer))
        teacher = distributed_config(get_config("distillation"))
        self.assertEqual(teacher["modules"]["teacher_device"]["params"]["output"], "teacher.instance")

    def test_scaler_skip_and_recover(self):
        model = torch.nn.Linear(2, 1)
        ctx = {"count": 1}
        manager = OptimizationManager(ctx)
        events = []
        manager._emit = lambda name, **k: events.append(name)
        manager.setup(model, amp=True, fail_on_nonfinite=False, normalizer="count")
        old = model.weight.detach().clone()
        scale = manager.scaler.get_scale()
        hook = model.weight.register_hook(lambda grad: torch.full_like(grad, torch.inf))
        ctx["train.loss"] = model(torch.ones(1, 2)).sum()
        manager()
        hook.remove()
        self.assertEqual(events, [])
        self.assertTrue(ctx["optim.main.skipped"])
        self.assertEqual(ctx["optim.main.step"], 0)
        self.assertLess(manager.scaler.get_scale(), scale)
        torch.testing.assert_close(model.weight, old)
        ctx["train.loss"] = model(torch.ones(1, 2)).sum()
        manager()
        self.assertEqual(events, ["optimizer_step"])
        self.assertFalse(torch.equal(model.weight, old))

    def test_scale_grows_only_after_consecutive_successes(self):
        model = torch.nn.Linear(1, 1)
        ctx = {"count": 1}
        manager = OptimizationManager(ctx)
        manager._emit = lambda *a, **k: None
        manager.setup(model, amp=True, fail_on_nonfinite=False, normalizer="count")
        manager.scaler.set_growth_interval(2)
        initial = manager.scaler.get_scale()
        for overflow, expected in ((False, 1), (True, 0.5), (False, 0.5), (False, 1)):
            if overflow:
                hook = model.weight.register_hook(lambda grad: grad * torch.inf)
            ctx["train.loss"] = model(torch.ones(1, 1)).sum()
            manager()
            if overflow:
                hook.remove()
            self.assertEqual(manager.scaler.get_scale(), initial * expected)
        self.assertEqual(ctx["optim.main.step"], 3)

    def test_gan_skips_only_the_failed_optimizer(self):
        from starling_ml import Engine

        for name, updates in (("optimizer_d", 1), ("optimizer", 3)):
            cfg = get_config("gan", max_steps=2)
            cfg["modules"][name]["params"].update(amp=True, fail_on_nonfinite=False)
            engine = Engine(cfg).setup()
            weight = next(engine.modules[name].model.parameters())

            def overflow_once(grad):
                hook.remove()
                return torch.full_like(grad, torch.inf)

            hook = weight.register_hook(overflow_once)
            ctx = engine.run().context.data
            self.assertEqual(ctx["run.step"], 2)
            self.assertEqual(ctx["optim.main.step"], 2)
            self.assertEqual(ctx["optim.discriminator.step"], updates)

    def test_factory_owns_distributed_weights(self):
        from unittest.mock import patch
        from starling_ml import Engine

        cfg = distributed_config(get_config("classification"), "cpu")
        with (patch("torch.distributed.is_initialized", return_value=True),
              patch("torch.distributed.get_world_size", return_value=2),
              patch("torch.distributed.get_rank", return_value=0),
              patch("torch.nn.parallel.DistributedDataParallel", side_effect=lambda model, **kw: model),
              Engine(cfg) as engine):
            state = engine.setup().state_dict()
        self.assertTrue(state["model"]["model.raw"])
        self.assertEqual(state["device"], {})
        self.assertEqual(state["ddp"], {})
