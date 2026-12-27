"""Примеры запускаем так же, как их запустит пользователь из корня проекта."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from starling_ml import (
    Engine,
    STANDARD_CONFIGS,
    compose,
    fragment,
    get_config,
    get_experiment_config,
    phase_module,
    read_config,
)
from starling_ml.distributed import distributed_config
from starling_ml.modules.data.general import SyntheticDataset
from starling_ml.ops.detection import decode_queries, detection_ap


ROOT = Path(__file__).resolve().parents[1]


def run_python(*args):
    result = subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=90
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout


class ConfigExamples(unittest.TestCase):
    def test_examples_are_current(self):
        for task in STANDARD_CONFIGS:
            with self.subTest(task=task):
                self.assertEqual(
                    read_config(ROOT / "configs/standard" / f"{task}.yaml"), get_config(task)
                )
        self.assertEqual(
            read_config(ROOT / "configs/segmentation_demo"), get_config("segmentation_validation")
        )

    def test_seed_and_validation_split(self):
        cfg = get_config("segmentation_validation", max_steps=1)
        cfg["constants"]["seed"] = 91
        a = Engine(cfg).run().context.data
        b = Engine(get_config("segmentation_validation", seed=91, max_steps=1)).run().context.data
        self.assertTrue(torch.equal(a["batch.input"], b["batch.input"]))
        self.assertFalse(
            torch.equal(a["data.dataset"][0]["input"], a["validation.dataset"][0]["input"])
        )

    def test_teacher_follows_device(self):
        cfg = distributed_config(get_config("distillation"), device="cuda:1")
        self.assertEqual(cfg["modules"]["teacher_device"]["params"]["device"], "$const:device")
        self.assertEqual(cfg["constants"]["device"], "cuda:1")

    def test_example_labels(self):
        self.assertEqual(
            {row["target"].item() for row in SyntheticDataset(task="classification")}, {0, 1, 2}
        )
        row = SyntheticDataset(task="language_model")[0]
        self.assertEqual(row["target"][-1].item(), -100)
        self.assertTrue(torch.equal(row["target"][:-1], row["input"][1:]))

    def test_phase_in_dict_key(self):
        part = phase_module("source", "mod.Dataset", params={"outputs": {"{phase}.x": "x"}})
        self.assertEqual(
            part.config["modules"]["train_source"]["params"]["outputs"], {"train.x": "x"}
        )

    def test_clear_pipeline(self):
        cfg = compose(
            fragment("a", pipeline=[{"signal": "start"}]),
            fragment("b", pipeline=[], pipeline_mode="replace"),
        )
        self.assertEqual(cfg["pipeline"], [])

    def test_one_writer(self):
        # Имитируем второй процесс, не создавая внешних задач и логов.
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_rank", return_value=1),
            patch("torch.distributed.get_world_size", return_value=2),
        ):
            cfg = get_experiment_config(
                "classification",
                monitoring=["text", "tensorboard", "clearml"],
                monitoring_options={"root": folder},
            )
            with Engine(cfg) as engine:
                engine.setup()
            self.assertFalse(any(p.is_file() for p in Path(folder).rglob("*")))

    def test_query_decoder(self):
        # Самый уверенный второй запрос — фон. В AP остаётся один верный объект.
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
        pred = decode_queries(
            [
                dict(
                    logits=torch.tensor([[8.0, 0.0], [0.0, 9.0]]),
                    boxes=boxes,
                    masks=torch.ones(2, 2, 2),
                )
            ]
        )
        self.assertEqual(pred[0]["labels"].tolist(), [0])
        self.assertEqual(pred[0]["masks"].dtype, torch.bool)
        truth = [dict(labels=torch.tensor([0]), boxes=boxes[:1], masks=torch.ones(1, 2, 2))]
        for masks in (False, True):
            self.assertEqual(detection_ap(pred, truth, 1, use_masks=masks)["map"], 1.0)


class CommandLineExamples(unittest.TestCase):
    def test_steps_override(self):
        cmd = ("-m", "starling_ml", "--config", "configs/standard/classification.yaml")
        self.assertIn("optimizer steps: 1", run_python(*cmd, "--steps", "1"))
        self.assertIn("optimizer steps: 3", run_python(*cmd))

    def test_full_demo(self):
        text = run_python("run_demo.py")
        self.assertIn("final step: 3", text)
        self.assertIn("final validation loss:", text)

    def test_passengers(self):
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / "train.csv"
            csv.write_text(
                "Pclass,Sex,Age,Fare,Survived\n1,male,,9,0\n2,female,20,11,1\n"
                + "3,male,42,,0\n1,female,44,12,1\n",
                encoding="utf-8",
            )
            self.assertIn("шагов 2", run_python("examples/train_titanic.py", str(csv)))
