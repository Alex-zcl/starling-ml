"""Локальные подмены SDK. Внешние соединения и реальные задачи не нужны."""

from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from starling_ml import compose, get_config, launch, monitoring_profile
from starling_ml.integrations.clearml import ClearMLLogger
from tests.test_saving import manager, saver


def draw(*args, **kwargs):
    return random.random(), torch.rand(3)


class TrackingTests(unittest.TestCase):
    def test_external_task(self):
        task = MagicMock(id="existing")
        logger = ClearMLLogger({})
        logger.setup(task=task)
        logger.close()
        task.close.assert_not_called()
        profile = monitoring_profile("clearml", clearml_task=task)
        cfg = compose(get_config("classification", max_steps=1), profile)
        self.assertEqual(cfg["modules"]["clearml_logger"]["params"]["task_id"], "existing")
        sdk = MagicMock()
        sdk.Task.get_task.return_value = task
        with patch.dict(sys.modules, {"clearml": sdk}):
            logger.setup(**cfg["modules"]["clearml_logger"]["params"])
            logger.close()
        sdk.Task.get_task.assert_called_once_with(task_id="existing")
        sdk.Task.init.assert_not_called()
        task.close.assert_not_called()

    def test_owned_last_and_rng(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = get_config("diffusion", max_steps=4)
            reference = launch(base)
            expected = draw()
            profile = monitoring_profile("clearml", "tensorboard", root=folder,
                                         upload_models=True, upload_checkpoints=True)
            cfg = compose(base, profile, manager(root, every_steps=2, keep=4),
                          saver("export", root / "models"))
            sdk, tb, task = MagicMock(), MagicMock(), MagicMock()
            sdk.Task.init.side_effect = lambda **kw: (draw(), task)[1]
            task.get_logger.return_value.report_scalar.side_effect = draw
            task.close.side_effect = draw
            tb.SummaryWriter.return_value.add_scalar.side_effect = draw
            tb.SummaryWriter.return_value.close.side_effect = draw
            events = []
            task.upload_artifact.side_effect = lambda **kw: events.append(kw["artifact_object"])
            with patch.dict(sys.modules, {"clearml": sdk, "torch.utils.tensorboard": tb}):
                launch(cfg)
                torch.testing.assert_close(draw(), expected, rtol=0, atol=0)
                self.assertEqual(events[-1], root / "step_4")
                self.assertEqual(len(events), 3)
                ops = [call[0] for call in task.mock_calls]
                self.assertLess(ops.index("upload_artifact", len(ops) - 2), ops.index("close"))
                task.reset_mock()
                tb.reset_mock()
                resumed = launch(resume=root / "step_2")
                torch.testing.assert_close(draw(), expected, rtol=0, atol=0)
                torch.testing.assert_close(resumed.modules["model"].state_dict(),
                                           reference.modules["model"].state_dict(), rtol=0, atol=0)
            task.close.assert_called_once()
            self.assertFalse(sdk.Task.init.call_args.kwargs["auto_connect_frameworks"]["pytorch"])
            scalars = task.get_logger.return_value.report_scalar.call_args_list
            self.assertEqual([x.kwargs["iteration"] for x in scalars], [3, 4])
            writer = tb.SummaryWriter.return_value
            self.assertEqual([x.args[-1] for x in writer.add_scalar.call_args_list], [3, 4])
            writer.close.assert_called_once()
