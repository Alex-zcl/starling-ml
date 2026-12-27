from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from starling_ml import compose, get_config, launch, module_fragment, monitoring_profile
from starling_ml.checkpoint import save_checkpoint
from tests.test_saving import manager, saver


class LaunchResumeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = compose(get_config("classification", max_steps=4),
                           manager(self.root, every_steps=2, keep=4))
        self.full = launch(self.cfg)
        self.path = self.root / "step_2"

    def test_explicit_and_saved(self):
        before = deepcopy(self.cfg)
        cfg = compose(self.cfg, monitoring_profile("console"))
        cfg["modules"]["recovery"]["params"]["every_steps"] = 1
        for config in (cfg, None):
            e = launch(config, resume=self.path)
            torch.testing.assert_close(e.modules["model"].state_dict(),
                                       self.full.modules["model"].state_dict(), rtol=0, atol=0)
        self.assertEqual(self.cfg, before)

    def test_incompatible(self):
        for module, key, value in [("optimizer", "lr", .4), ("batch", "batch_size", 3),
                                   ("dataset", "kwargs", {}), ("model", "kwargs", {"width": 100})]:
            cfg = deepcopy(self.cfg)
            cfg["modules"][module]["params"][key] = value
            with self.assertRaisesRegex(ValueError, "modules." + module + ".params." + key):
                launch(cfg, resume=self.path)
        cfg = compose(self.cfg, module_fragment("restore",
                      "starling_ml.modules.monitoring.checkpoint.LoadCheckpoint", {"path": "unused"}))
        with self.assertRaisesRegex(ValueError, "LoadCheckpoint"):
            launch(cfg, resume=self.path)

    def test_extension_and_v1(self):
        cfg = deepcopy(self.cfg)
        cfg["constants"]["max_steps"] = 5
        with self.assertWarnsRegex(UserWarning, "Продление"):
            self.assertEqual(launch(cfg, resume=self.root / "step_4").context.data["run.step"], 5)
        path = save_checkpoint(self.full, self.root / "old.pt")
        with self.assertRaisesRegex(ValueError, "config.yaml"):
            launch(resume=path)
        with self.assertWarnsRegex(UserWarning, "LR"):
            self.assertEqual(launch(self.cfg, resume=path).context.data["run.step"], 4)

    def test_pretrained(self):
        cfg = compose(get_config("classification", max_steps=1), saver("weights", self.root))
        original = launch(cfg)
        weights = next(self.root.glob("*.pt"))
        fresh = get_config("classification", max_steps=0)
        fresh["modules"]["model"]["params"]["pretrained"] = str(weights)
        result = launch(fresh)
        self.assertEqual(result.context.data["run.step"], 0)
        torch.testing.assert_close(original.context.data["model.instance"].state_dict(),
                                   result.context.data["model.instance"].state_dict())
        path = save_checkpoint(result, self.root / "new")
        weights.unlink()
        launch(resume=path)


class PlanTests(unittest.TestCase):
    def test_gan_and_accumulation(self):
        for task in ("gan", "classification"):
            with self.subTest(task=task), TemporaryDirectory() as root:
                cfg = compose(get_config(task, max_steps=4), manager(root, every_steps=2))
                names = ["model", "optimizer"]
                if task == "gan":
                    names.extend(["optimizer_d", "discriminator"])
                else:
                    cfg["modules"]["optimizer"]["params"]["accumulation"] = 2
                full = launch(cfg)
                resumed = launch(cfg, resume=Path(root) / "step_2")
                for name in names:
                    torch.testing.assert_close(full.modules[name].state_dict(),
                                               resumed.modules[name].state_dict(), rtol=0, atol=0)
                self.assertEqual(full.context.data["run.step"], resumed.context.data["run.step"])

    def test_scheduler_extension(self):
        with TemporaryDirectory() as root:
            cfg = compose(
                get_config("classification", max_steps=2), manager(root),
                module_fragment("scheduler", "starling_ml.modules.control.training.LRScheduler",
                                dict(optimizer="$ctx:optim.main.optimizer",
                                     scheduler="CosineAnnealingLR", T_max="$const:max_steps"),
                                {"reads": ["optim.main.optimizer"]}),
            )
            launch(cfg)
            cfg["constants"]["max_steps"] = 3
            with self.assertRaisesRegex(ValueError, "modules.scheduler.params.T_max"):
                launch(cfg, resume=Path(root) / "step_2")
