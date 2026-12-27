from copy import deepcopy
import os
import unittest
from unittest.mock import patch

from starling_ml import get_config, launch
from starling_ml.distributed import distributed_session


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.config = get_config("classification", max_steps=2)

    def test_local(self):
        before = deepcopy(self.config)
        engine = launch(self.config)
        self.assertEqual(engine.context.data["run.step"], 2)
        self.assertEqual(before, self.config)

    @patch("torch.cuda.device_count", return_value=4)
    def test_mapping(self, count):
        with patch("starling_ml.launcher._train") as train, patch("torch.multiprocessing.spawn") as spawn:
            with patch.dict(os.environ, RANK="1", LOCAL_RANK="1", WORLD_SIZE="2"):
                launch(self.config, devices=[1, 3])
                train.assert_called_once_with(self.config, "cuda:3", True)
                spawn.assert_not_called()
                with self.assertRaises(ValueError):
                    launch(self.config, [0])
            launch(self.config, [1])
            train.assert_called_with(self.config, "cuda:1", False)
            launch(self.config, [1, 3])
            self.assertEqual(spawn.call_args.kwargs["nprocs"], 2)
            for devices in ([], [0, 0], [-1], [4], [True]):
                with self.assertRaises(ValueError):
                    launch(self.config, devices)
            self.config["constants"]["device"] = "cuda:2"
            with self.assertRaises(ValueError):
                launch(self.config, [1])

    def test_borrowed_group(self):
        with (patch("torch.distributed.is_initialized", return_value=True),
              patch("torch.distributed.get_rank", return_value=0),
              patch("torch.distributed.destroy_process_group") as destroy):
            with distributed_session() as rank:
                self.assertEqual(rank, 0)
            destroy.assert_not_called()
