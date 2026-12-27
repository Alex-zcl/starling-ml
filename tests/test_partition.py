import unittest
from unittest.mock import patch

from starling_ml import analyze_config, get_config
from starling_ml.distributed import distributed_config
from starling_ml.modules.data.general import BatchSource


def source(size, **options):
    module = BatchSource({})
    module.setup([{"index": i} for i in range(size)], {"ids": "index"},
                 batch_size=2, distributed=True, reset_on=["validation_start"], **options)
    return module


def batches(module):
    result = []
    while True:
        try:
            module()
        except StopIteration:
            return result
        result.append(module.context["ids"].tolist())


@patch("torch.distributed.is_initialized", return_value=True)
@patch("torch.distributed.get_world_size", return_value=2)
class PartitionTests(unittest.TestCase):
    def test_completed_validation_from_v05(self, *_):
        for rank in (0, 1):
            with patch("torch.distributed.get_rank", return_value=rank):
                module = source(5, cycle=False, shuffle=False)
                module.name = "validation_batch"
                old = dict(module.state_dict(), rank=0, world=1, order=list(range(5)), cursor=5)
                old.pop("distributed", None)
                module.load_state_dict(old)
                self.assertEqual(batches(module), [])
                module.reaction("validation_start")
                self.assertEqual(module.order, list(range(rank, 5, 2)))
                self.assertEqual(old["order"], list(range(5)))
                for change in (dict(cursor=2), dict(dataset_length=6), dict(batch_size=3),
                               dict(world=3), dict(rank=1), dict(distributed=False)):
                    with self.assertRaises(ValueError):
                        module.load_state_dict(dict(old, **change))
                module.name = "batch"
                with self.assertRaises(ValueError):
                    module.load_state_dict(old)

    def test_empty_pre_sharded_validation(self, *_):
        with (patch("torch.distributed.get_rank", return_value=1),
              patch("starling_ml.modules.data.general.global_any", return_value=True) as any_data):
            module = BatchSource({})
            module.setup([], {}, cycle=False, pre_sharded=True)
            self.assertEqual(batches(module), [])
            any_data.assert_called_once_with(False)
            any_data.return_value = False
            with self.assertRaisesRegex(ValueError, "Nonempty"):
                module.setup([], {}, cycle=False, pre_sharded=True)
            with self.assertRaises(ValueError):
                module.setup([], {}, cycle=True, pre_sharded=True)

    def test_exact_validation(self, *_):
        for size, expected in ((5, [[[0, 2], [4]], [[1, 3]]]), (1, [[[0]], []])):
            for rank in (0, 1):
                with patch("torch.distributed.get_rank", return_value=rank):
                    module = source(size, cycle=False, shuffle=False)
                    for _ in range(2):
                        module.reaction("validation_start")
                        self.assertEqual(batches(module), expected[rank])
        with self.assertRaises(ValueError):
            source(0, cycle=False)

    def test_train_and_cursor(self, *_):
        orders = []
        for rank in (0, 1):
            with patch("torch.distributed.get_rank", return_value=rank):
                module = source(7)
                orders.append(module.order)
                module()
                clone = source(7)
                clone.load_state_dict(module.state_dict())
                for _ in range(4):
                    module()
                    clone()
                    self.assertEqual(module.context["ids"].tolist(), clone.context["ids"].tolist())
        self.assertEqual([len(x) for x in orders], [3, 3])
        self.assertTrue(set(orders[0]).isdisjoint(orders[1]))


class AdaptationTests(unittest.TestCase):
    def test_sources(self):
        cfg = get_config("segmentation_validation")
        ddp = distributed_config(cfg)
        self.assertTrue(analyze_config(ddp).ok)
        self.assertTrue(ddp["modules"]["validation_batch"]["params"]["distributed"])
        cfg["modules"]["validation_batch"]["params"]["distributed"] = False
        adapted = distributed_config(cfg)["modules"]["validation_batch"]["params"]
        self.assertTrue(adapted["pre_sharded"])
        self.assertFalse(adapted["distributed"])
        del cfg["modules"]["validation_batch"]["params"]["distributed"]
        cfg["modules"]["batch"]["params"]["distributed"] = False
        cfg["modules"]["validation_batch"]["class"] = "starling_ml.modules.data.loader.DataLoaderSource"
        ddp = distributed_config(cfg)
        self.assertFalse(ddp["modules"]["batch"]["params"]["distributed"])
        self.assertNotIn("distributed", ddp["modules"]["validation_batch"]["params"])
