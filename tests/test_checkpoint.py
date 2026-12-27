"""Один каталог эксперимента, отдельные локальные состояния."""

import json
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.multiprocessing import spawn

from starling_ml import Engine, get_config
from starling_ml.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from starling_ml.checkpoint.storage import save_v2
from starling_ml.distributed import distributed_session


def write_pair(rank, root):
    root = Path(root)
    with distributed_session("gloo", rank=rank, world_size=2, init_method=(root / "store").as_uri()):
        scope = {"mixed": {"value": "shared", "cache": "none"}, "logger": "none"}
        state = {"mixed": dict(value=7, rank=rank, cache=object()), "logger": object()}
        path = save_v2(lambda: state, lambda _: scope, root / "step_2", 2)
        assert read_checkpoint(path)["modules"] == {"mixed": dict(value=7, rank=rank)}
        def fail():
            if rank:
                raise OSError("no space")
            return state

        try:
            save_v2(fail, lambda _: scope, root / "step_3", 3)
        except RuntimeError as error:
            assert "no space" in str(error)
        else:
            raise AssertionError("Ошибка должна быть видна обоим процессам")
        assert not (root / "step_3").exists()
        assert "value" not in torch.load(path / f"rank_{rank}.pt", weights_only=False)["modules"]["mixed"]


class CheckpointTests(unittest.TestCase):
    def test_reject_live_object(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(TypeError, "modules.client"):
                save_v2(lambda: {"client": object()}, lambda _: {"client": "local"},
                        Path(root) / "step_1", 1)
            self.assertFalse(list(Path(root).iterdir()))

    def test_pair(self):
        with TemporaryDirectory() as root:
            spawn(write_pair, (root,), nprocs=2)
            self.assertEqual(torch.load(Path(root) / "step_2/shared.pt", weights_only=True),
                             {"mixed": {"value": 7}})

    def test_formats(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = get_config("classification", max_steps=1)
            engine = Engine(cfg).run()
            for name in ("old.pt", "step_1"):
                path = save_checkpoint(engine, root / name)
                restored = load_checkpoint(Engine(cfg), path).run()
                self.assertEqual(restored.context.data["run.step"], 1)
            self.assertTrue((path / "config.yaml").exists())
            (path / "manifest.json").write_text(json.dumps({"format_version": 9}))
            with self.assertRaisesRegex(ValueError, "format"):
                read_checkpoint(path)

    def test_private_config(self):
        with TemporaryDirectory() as root:
            path = save_v2(dict, lambda _: {}, Path(root) / "step_0", 0, {"api_key": "private"})
            self.assertFalse((path / "config.yaml").exists())


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "checkpoints"
        self.last = self.root.parent / "last"

    def save(self, step, keep=2):
        return save_v2(dict, lambda _: {}, self.root / f"step_{step}", step,
                       experiment_id="test", keep=keep)

    def test_missing_and_corrupt(self):
        self.save(1)
        latest = self.save(2)
        for missing in (False, True):
            part = latest / "rank_0.pt"
            if missing:
                part.unlink()
            else:
                part.write_bytes(b"bad")
            with self.assertRaises((ValueError, FileNotFoundError)):
                read_checkpoint(latest)
            with self.assertWarnsRegex(UserWarning, "шаг 1"):
                self.assertEqual(read_checkpoint(self.last)["manifest"]["step"], 1)

    def test_publish_failure_and_retention(self):
        path = self.save(1)
        with patch("starling_ml.checkpoint.storage._pointer", side_effect=OSError):
            with self.assertRaises(OSError):
                self.save(2, keep=1)
        self.assertEqual(read_checkpoint(self.root / "last.json")["manifest"]["step"], 1)
        self.assertNotEqual(path, self.save(1))
        self.assertTrue(path.exists())
        self.save(3)
        self.assertFalse(path.exists())
        self.assertTrue((self.root / "step_2").exists())  # Не попал в историю.
