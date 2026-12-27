import os
from pathlib import Path
import random
import signal as signals
from tempfile import TemporaryDirectory
import unittest

import torch

from starling_ml import Engine, Module, compose, get_config, launch, module_fragment
from starling_ml.checkpoint import read_checkpoint
from tests.test_saving import manager


class Interrupt(Module):
    def setup(self):
        self.events = []

    def reaction(self, signal, source=None, **data):
        self.events.append(signal)
        if signal == "checkpoint_loaded":
            random.random()
            torch.rand(3)
        if signal == "run_step_end" and data["step"] == 2:
            os.kill(os.getpid(), signals.SIGTERM)


class ControlTests(unittest.TestCase):
    def test_interrupted_and_resumed(self):
        with TemporaryDirectory() as root:
            original = signals.getsignal(signals.SIGTERM)
            base = get_config("diffusion", max_steps=4)
            reference = launch(base)
            cfg = compose(base, manager(root), module_fragment("probe", __name__ + ".Interrupt"))
            stopped = launch(cfg)
            self.assertEqual(stopped.context.data["run.step"], 2)
            self.assertEqual(signals.getsignal(signals.SIGTERM), original)
            self.assertEqual(stopped.modules["probe"].events.count("checkpoint_saved"), 1)
            resumed = launch(resume=Path(root) / "last.json")
            events = resumed.modules["probe"].events
            self.assertEqual(events[0], "checkpoint_loaded")
            self.assertEqual(events.count("checkpoint_loaded"), 1)
            torch.testing.assert_close(reference.modules["model"].state_dict(),
                                       resumed.modules["model"].state_dict(), rtol=0, atol=0)

    def test_second_optimizer_and_skip(self):
        with TemporaryDirectory() as root:
            cfg = compose(get_config("gan"), manager(root, save_on_exit=False))
            with Engine(cfg) as engine:
                engine.setup()
                engine.signal("checkpoint_requested")
                engine.signal("step_skipped")
                self.assertEqual(engine.context.data["run.step"], 0)
                other = engine.modules["optimizer_d"]
                other.pending_count = 1
                engine.signal("step_finalized")
                with self.assertRaisesRegex(RuntimeError, "boundary"):
                    engine.state_dict()
                self.assertFalse(list(Path(root).iterdir()))
                other.pending_count = 0
                engine.run()
                self.assertEqual(read_checkpoint(Path(root) / "last.json")["manifest"]["step"], 1)
