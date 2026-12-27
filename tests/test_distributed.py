import unittest

import torch

from starling_ml import distributed as sync


class LocalOperations(unittest.TestCase):
    def test_without_group(self):
        self.assertTrue(sync.is_main_process())
        x = torch.tensor([2., 4.], requires_grad=True)
        for func in (sync.global_min, sync.global_max, sync.broadcast):
            result = func(x)
            self.assertFalse(result.requires_grad)
            torch.testing.assert_close(result, x)
        torch.testing.assert_close(sync.gather(x), [x])
        sync.global_mean(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))
        self.assertIs(sync.global_all(False), False)
        self.assertIs(sync.global_any(True), True)
        with self.assertRaises(ValueError):
            sync.broadcast(x, src=1)

    def test_reads_current_value(self):
        context = {}
        module = sync.Synchronize(context)
        module.setup("local", "total")
        for i in [3, 5]:
            context["local"] = torch.tensor(i)
            module()
            self.assertEqual(context["total"].item(), i)
        with self.assertRaises(ValueError):
            module.setup("local", "local")
