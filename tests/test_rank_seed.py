import random
import unittest
from unittest.mock import patch

import torch

from starling_ml.modules.processing.runtime import Seed
from starling_ml.ops.tasks import diffusion_sample


def samples():
    _, times, noise = diffusion_sample(torch.zeros(16, 4))
    dropout = torch.nn.functional.dropout(torch.ones(64))
    return times, noise, dropout, random.random()


class RankSeedTests(unittest.TestCase):
    @patch("torch.distributed.is_initialized", return_value=True)
    @patch("torch.distributed.get_world_size", return_value=2)
    def test_shared_initialization_and_independent_randomness(self, *_):
        def run(rank):
            with patch("torch.distributed.get_rank", return_value=rank):
                module = Seed({})
                module.setup(91)
                initial = torch.nn.Linear(4, 4).weight.detach()
                module.ready()
                return initial, samples()

        initial, first = run(0)
        other, second = run(1)
        torch.testing.assert_close(initial, other)
        for a, b in zip(first, second):
            self.assertFalse(torch.equal(a, b) if torch.is_tensor(a) else a == b)
        torch.testing.assert_close(second, run(1)[1], rtol=0, atol=0)

    @patch("torch.distributed.is_initialized", return_value=True)
    @patch("torch.distributed.get_world_size", return_value=2)
    @patch("torch.distributed.get_rank", return_value=1)
    def test_restore_before_ready_preserves_rng(self, *_):
        module = Seed({})
        module.setup(42)
        module.load_state_dict({})
        torch.manual_seed(123)
        state = torch.get_rng_state()
        module.ready()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
