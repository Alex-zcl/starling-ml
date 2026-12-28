import random
from tempfile import TemporaryDirectory
import unittest

import torch

from starling_ml import Engine, compose, get_config, module_fragment
from starling_ml.core.context import Context
from starling_ml.modules.data.general import BatchSource
from starling_ml.modules.data.loader import DataLoaderSource
from starling_ml.modules.data.synthetic import SyntheticSegmentationBatch
from tests.test_saving import manager


class Prefetched:
    def __init__(self):
        self.position = 0
        self.queue = list(range(1, 9))

    def __iter__(self):
        while self.position < len(self.queue):
            self.position += 1
            yield [self.queue[self.position - 1]]

    def state_dict(self):
        return self.position

    def load_state_dict(self, state):
        self.position = state


class DataResumeTests(unittest.TestCase):
    def test_consumed(self):
        def create():
            loader = DataLoaderSource(Context({}, {"data": {"creates": ["id"]}}).view("data"))
            loader.setup(Prefetched(), ["id"])
            return loader

        loader = create()
        for _ in range(5):
            loader()
        other = create()
        other.load_state_dict(loader.state_dict())
        other()
        self.assertEqual(other.context["id"], 6)

    def test_identity_and_tail(self):
        def source(identity):
            data = BatchSource(Context({}, {"data": {"creates": ["id"]}}).view("data"))
            data.setup([{"id": i} for i in range(5)], {"id": "id"}, batch_size=2, dataset_id=identity)
            return data

        data = source("a")
        data()
        data()
        state = data.state_dict()
        with self.assertRaisesRegex(ValueError, "dataset_id"):
            source("b").load_state_dict(state)
        other = source("a")
        other.load_state_dict(state)
        data()
        other()
        self.assertEqual(len(data.context["id"]), 1)
        torch.testing.assert_close(other.context["id"], data.context["id"])

    def test_private_generator(self):
        source = SyntheticSegmentationBatch({})
        source.setup()
        source()
        state = source.state_dict()
        source()
        expected = source.context["batch.image"]
        source.load_state_dict(state)
        source()
        torch.testing.assert_close(expected, source.context["batch.image"], rtol=0, atol=0)

    def test_rng_after_ready(self):
        def values():
            return random.random(), torch.rand(3)

        with TemporaryDirectory() as root:
            cfg = get_config("diffusion", max_steps=4)
            expected = Engine(cfg).run()
            rng = values()
            saved = compose(cfg, manager(root, every_steps=2))
            Engine(saved).run()
            torch.testing.assert_close(values(), rng, rtol=0, atol=0)
            restore = module_fragment("restore", "starling_ml.modules.monitoring.checkpoint.LoadCheckpoint",
                                      dict(path=root + "/step_2"))
            resumed = Engine(compose(saved, restore)).run()
            torch.testing.assert_close(values(), rng, rtol=0, atol=0)
            torch.testing.assert_close(resumed.modules["model"].state_dict(),
                                       expected.modules["model"].state_dict(), rtol=0, atol=0)
