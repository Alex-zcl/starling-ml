import unittest
from unittest.mock import patch

import torch

from starling_ml.modules.optimization import OptimizationManager


class DecisionTests(unittest.TestCase):
    def test_one_reduction_per_set_of_flags(self):
        model = torch.nn.Linear(2, 1)
        ctx = {"train.loss": model(torch.ones(1, 2)).sum()}
        manager = OptimizationManager(ctx)
        manager.setup(model, accumulation_mode="micro_mean")
        manager._emit = lambda *a, **k: None
        path = "starling_ml.modules.optimization."
        with (patch(path + "dist") as dist, patch(path + "global_mean", side_effect=lambda x: x),
              patch(path + "global_all", side_effect=lambda flags: flags) as reduce):
            dist.is_initialized.return_value = True
            manager()
        # Вход, значение окна, градиенты. Раньше было шесть отдельных редукций.
        self.assertEqual([call.args[0].numel() for call in reduce.call_args_list], [3, 3, 2])

    def test_bad_value_with_finite_derivative_drops_window(self):
        for mode in ("exact", "micro_mean"):
            model = torch.nn.Linear(2, 1)
            ctx = {"count": 1}
            manager = OptimizationManager(ctx)
            manager._emit = lambda *a, **k: None
            manager.setup(model, accumulation=2, accumulation_mode=mode,
                          fail_on_nonfinite=False, normalizer="count")
            old = model.weight.detach().clone()
            for shift in (0., float("nan")):
                ctx["train.loss"] = model(torch.ones(1, 2)).sum() + shift
                manager()
            self.assertTrue(ctx["optim.main.skipped"])
            self.assertEqual(manager.pending_count, 0)
            self.assertEqual(ctx["optim.main.step"], 0)
            torch.testing.assert_close(model.weight, old)

    def test_external_scalar_needs_normalizer_in_exact(self):
        model = torch.nn.Linear(2, 1)
        manager = OptimizationManager({"train.loss": model(torch.ones(1, 2)).sum()})
        manager.setup(model)
        with self.assertRaisesRegex(ValueError, "normalizer"):
            manager()

    def test_group_closed_only_if_owned_on_error(self):
        from starling_ml.distributed import distributed_session

        with (patch("torch.distributed.is_initialized", side_effect=[False, True]),
              patch("torch.distributed.init_process_group"),
              patch("torch.distributed.get_rank", return_value=0),
              patch("torch.distributed.destroy_process_group") as destroy,
              patch("torch.distributed.barrier") as barrier):
            with self.assertRaisesRegex(ValueError, "worker"):
                with distributed_session("gloo"):
                    raise ValueError("worker failed")
            destroy.assert_called_once()
            barrier.assert_not_called()
