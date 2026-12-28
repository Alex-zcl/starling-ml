import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from starling_ml import Engine, compose, get_config, module_fragment
from starling_ml.checkpoint import read_checkpoint
from starling_ml.modules.saving import ModelSaver


def manager(root, **params):
    return module_fragment("recovery", "starling_ml.modules.monitoring.checkpoint.CheckpointManager",
                           dict(directory=str(root), **params), {"reads": ["run.step"]})


def saver(name, root, **params):
    keys = ["model.instance", "run.step"]
    if "monitor" in params:
        keys.append(params["monitor"])
    return module_fragment(name, "starling_ml.modules.saving.model.ModelSaver",
                           dict(directory=str(root), model="$ctx:model.instance", **params),
                           {"reads": keys})


class SavingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_two_savers_before_snapshot(self):
        root = self.root
        cfg = compose(get_config("segmentation_validation", max_steps=4),
                      manager(root, every_steps=1),
                      saver("save_dice", root, monitor="metrics.validation.dice_mean", mode="max", keep=2),
                      saver("last", root, signal="run_end"))
        engine = Engine(cfg).run()
        data = read_checkpoint(root / "last.json")["modules"]
        for name in ("save_dice", "last"):
            self.assertEqual(data[name], engine.modules[name].state_dict())
        self.assertEqual(len(list(root.glob("*.pt"))), 3)
        self.assertEqual(len(list(root.glob("step_*"))), 2)
        self.assertIsNotNone(data["save_dice"]["best"])

    def test_gan_export(self):
        cfg = compose(get_config("gan", max_steps=3), saver("g", self.root, every_steps=2))
        engine = Engine(cfg).run()
        weights = torch.load(next(self.root.glob("*.pt")), weights_only=True)
        engine.context.data["model.instance"].load_state_dict(weights)
        self.assertEqual(engine.modules["g"].history[0]["step"], 2)

    def test_clock_and_request(self):
        cfg = compose(get_config("classification", max_steps=3),
                      manager(self.root, every_minutes=1, save_on_exit=False))
        with patch("time.monotonic", return_value=0) as clock:
            with Engine(cfg) as engine:
                engine.setup()
                engine.signal("checkpoint_requested")
                engine.signal("step_finalized")
                clock.return_value = 61
                engine.run()
        self.assertEqual({p.name for p in self.root.iterdir()}, {"step_0", "step_1", "last.json"})

    def test_restore_ranking(self):
        context = {"run.step": 1, "metrics.validation.x": 3.}
        model = torch.nn.Linear(1, 1)
        def create():
            module = ModelSaver(context)
            module.name = "min"
            module._emit = lambda *a, **k: None
            module.setup(model, self.root, monitor="metrics.validation.x")
            return module

        first = create()
        first.reaction("metrics_ready", prefix="metrics.validation", phase="validation")
        loaded = create()
        loaded.load_state_dict(first.state_dict())
        for step, value in enumerate([4., float("nan"), 3.], 2):
            context.update({"run.step": step, "metrics.validation.x": value})
            loaded.reaction("metrics_ready", prefix="metrics.validation", phase="validation")
        self.assertEqual(loaded.history, first.history)
        self.assertEqual(len(list(self.root.iterdir())), 1)
