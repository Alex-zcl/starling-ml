"""Проверяем порядок событий с обеих сторон отправителя и аварийные пути."""

import unittest
from unittest.mock import Mock, patch

from starling_ml import Engine, Module, get_config, module_fragment, compose


class Listener(Module):
    def setup(self):
        self.events = []

    def reaction(self, signal, source=None, **data):
        self.events.append((signal, data.get("phase")))

    def names(self):
        return [name for name, _ in self.events]


class BoundaryStop(Module):
    def setup(self, event, step):
        self.event, self.step = event, step

    def reaction(self, signal, source=None, **data):
        if signal == self.event and data.get("step") == self.step:
            self.signal("stop_requested")


class Sender(Module):
    def reaction(self, signal, source=None, **data):
        if signal == "outer":
            self.signal("inner")
        elif signal == "error":
            self.signal("discard")
            raise RuntimeError("error")
        elif signal == "cycle":
            self.signal("cycle")


def trace(name):
    return module_fragment(name, __name__ + ".Listener")


class SignalTests(unittest.TestCase):
    def test_stop_after_finalization_or_skip(self):
        for event, step in (("step_finalized", 1), ("step_finalized", 2), ("step_skipped", None)):
            stop = module_fragment("stop", __name__ + ".BoundaryStop", dict(event=event, step=step))
            cfg = compose(get_config("segmentation_validation", max_steps=4), stop, trace("log"))
            cfg["pipeline"][-1]["while"]["max_stalled"] = 2
            engine = Engine(cfg).setup()
            if event == "step_skipped":
                engine.modules["optimizer"].fail_on_nonfinite = False
                weight = next(engine.context.data["model.raw"].parameters())
                weight.register_hook(lambda grad: grad * float("inf"))
            # Имитируем группу только для контроллера. Настоящие два процесса — в check_control.
            with (patch("starling_ml.modules.control.phase.dist") as phase_dist,
                  patch("starling_ml.modules.control.run.dist") as run_dist):
                phase_dist.is_initialized.return_value = run_dist.is_initialized.return_value = True
                engine.run()
            ctx = engine.context.data
            self.assertEqual(ctx["run.step"], step or 0)
            self.assertEqual(ctx["optim.main.step"], step or 0)
            self.assertEqual(ctx["run.validation_index"], 2 if step else 1)
            self.assertEqual(engine.modules["log"].names().count("step_finalized"), step or 0)

    def test_fifo_and_cleanup(self):
        cfg = compose(trace("a"), module_fragment("send", __name__ + ".Sender"), trace("b"))
        with Engine(cfg) as e:
            e.setup()
            e.signal("outer")
            with self.assertRaises(RuntimeError):
                e.signal("error")
            e.signal("next")
            self.assertEqual(e.modules["a"].names(), ["outer", "inner", "error", "next"])
            self.assertEqual(e.modules["b"].names(), ["outer", "inner", "next"])
            with self.assertRaisesRegex(RuntimeError, "cycle"):
                e.signal("cycle")

    def test_phase_order_and_step_count(self):
        cfg = compose(
            trace("first"), get_config("segmentation_validation", max_steps=3), trace("last")
        )
        cfg["modules"]["optimizer"]["params"]["accumulation"] = 2
        e = Engine(cfg).run()
        names = e.modules["first"].names()
        self.assertEqual(names, e.modules["last"].names())
        self.assertEqual(names[0], "run_started")
        self.assertEqual(e.modules["first"].events[1], ("phase_started", "validation"))
        self.assertEqual(names[-1], "run_end")
        self.assertEqual(names.count("step_finalized"), 3)
        self.assertEqual(names.count("validation_end"), 3)
        self.assertEqual(e.context.data["optim.main.micro_step"], 6)
        self.assertLess(names.index("step_completed"), names.index("run_step_end"))

    def test_early_stop_waits_for_metrics(self):
        early = module_fragment(
            "stop",
            "starling_ml.modules.control.training.EarlyStopping",
            {
                "metric": "metrics.validation.dice_mean",
                "mode": "max",
                "min_delta": 1.0,
                "patience": 1,
            },
            {"reads": ["metrics.validation.dice_mean"]},
        )
        cfg = compose(get_config("segmentation_validation", max_steps=6), early, trace("trace"))
        e = Engine(cfg).run()
        self.assertEqual(e.context.data["run.step"], 2)
        names = e.modules["trace"].names()
        self.assertEqual(names.count("train_resume"), 1)
        self.assertEqual(names.count("step_finalized"), 2)
        self.assertEqual(names[-1], "run_end")

    def test_spurious_validation_end(self):
        with Engine(get_config("classification")) as e:
            e.setup()
            with self.assertRaises(ValueError):
                e.signal("phase_completed", phase="validation")
            self.assertEqual(e.context.data["phase.cycle"], 0)

    def test_schedule_once_per_step(self):
        schedule = module_fragment(
            "ramp",
            "starling_ml.modules.control.weights.LinearWeightSchedule",
            {"output": "weight", "start": 0.0, "target": 1.0, "steps": 2},
            {"reads": ["run.step"], "creates": ["weight"]},
        )
        e = Engine(
            compose(get_config("classification", max_steps=2), schedule, trace("trace"))
        ).run()
        self.assertEqual(e.modules["trace"].names().count("weights_changed"), 2)
        self.assertEqual(e.context.data["weight"], 1.0)

    def test_phase_guard_before_next_batch(self):
        cfg = get_config("segmentation_validation", max_steps=3)
        # Пользователь случайно удалил обработку только периодической валидации.
        cfg["pipeline"][-1]["while"]["body"].pop()
        e = Engine(cfg)
        with self.assertRaisesRegex(RuntimeError, "phase_completed"):
            e.run()
        self.assertEqual(e.context.data["optim.main.step"], 2)

    def test_zero_steps(self):
        engine = Engine(compose(get_config("classification", max_steps=0), trace("log"))).run()
        self.assertEqual(engine.context.data["run.status"], "finished")
        self.assertNotIn("step_finalized", engine.modules["log"].names())


class CleanupTests(unittest.TestCase):
    def test_partial_setup_and_reverse_close(self):
        cfg = get_config("classification")
        model = cfg["modules"].pop("model")
        cfg["modules"]["model"] = model
        e = Engine(cfg)
        closed = []
        for name in ("model", "device", "forward"):
            e.modules[name].close = lambda name=name: closed.append(name)
        e.modules["forward"].setup = Mock(side_effect=RuntimeError("setup failed"))
        with self.assertRaisesRegex(RuntimeError, "setup failed"):
            e.setup()
        e.close()
        self.assertEqual(closed, ["forward", "device", "model"])
        with self.assertRaises(RuntimeError):
            e.run()

    def test_failed_ready(self):
        e = Engine(get_config("classification"))
        e.modules["model"].ready = Mock(side_effect=ValueError("ready"))
        e.modules["model"].close = Mock(side_effect=RuntimeError("cleanup"))
        with self.assertRaisesRegex(ValueError, "ready"):
            e.setup()
        with self.assertRaises(RuntimeError):
            e.setup()
        e.modules["model"].close.assert_called_once()

    def test_logger_close_is_idempotent(self):
        from starling_ml.integrations.tensorboard import TensorBoardLogger
        from starling_ml.integrations.clearml import ClearMLLogger

        for cls, attr in [(TensorBoardLogger, "writer"), (ClearMLLogger, "task")]:
            logger = cls({})
            logger.close()
            resource = Mock()
            setattr(logger, attr, resource)
            logger.close()
            logger.close()
            resource.close.assert_called_once()
