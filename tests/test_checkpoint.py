"""Один каталог эксперимента, отдельные локальные состояния."""

import json
from pathlib import Path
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
        assert "value" not in torch.load(path / f"rank_{rank}.pt", weights_only=False)["modules"]["mixed"]


class CheckpointTests(unittest.TestCase):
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
            path = save_v2(dict, lambda _: {}, root, 0, {"api_key": "private"})
            self.assertFalse((path / "config.yaml").exists())
