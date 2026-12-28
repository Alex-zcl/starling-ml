"""Независимый экспорт параметров одной сети для инференса или нового запуска."""

from math import isfinite
from pathlib import Path
import re
from uuid import uuid4

import torch

from ...core.module import Module
from ...core.validation import count
from ...distributed import is_main_process
from ...ops.tensors import scalar


class ModelSaver(Module):
    checkpoint_scope = "shared"

    def setup(self, model, directory, monitor=None, mode="min", keep=1, every_steps=None,
              signal=None, phase=None, step_key="run.step"):
        if mode not in ("min", "max"):
            raise ValueError("mode должен быть min или max")
        if monitor and (every_steps or signal):
            raise ValueError("Для периодического экспорта задайте отдельный ModelSaver")
        self.model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        self.directory = Path(directory)
        self.monitor, self.mode, self.phase = monitor, mode, phase
        self.step_key = step_key
        self.keep = count(keep, 1)
        self.every = count(every_steps, 1) if every_steps is not None else None
        self.event = signal or ("run_end" if not monitor and not self.every else None)
        self.history = []
        self.best = None
        self.owner = uuid4().hex

    def reaction(self, signal, source=None, **payload):
        if not is_main_process():
            return
        if self.monitor:
            prefix = self.monitor.rpartition(".")[0]
            if signal != "metrics_ready" or payload.get("prefix") != prefix:
                return
            phase = self.phase or prefix.rpartition(".")[2]
            if phase != payload.get("phase"):
                return
            score = scalar(self.context[self.monitor])
            if not isfinite(score):
                return
        elif signal == self.event or (self.every and signal == "step_finalized"
                                      and self.context[self.step_key] % self.every == 0):
            score = None
        else:
            return
        self._export(int(self.context[self.step_key]), score)

    def _export(self, step, score):
        if self.history and any(item["step"] == step for item in self.history):
            return
        # Уникальное имя позволяет откатить эксперимент без перезаписи будущих экспортов.
        label = re.sub(r"[^\w.-]", "_", self.name)
        name = f"{label}_{self.owner}_{step}_{uuid4().hex}.pt"
        item = dict(step=step, score=score, file=name)
        history = self.history + [item]
        if score is not None:
            # При равенстве на границе top-k остаётся более ранний файл.
            history.sort(key=lambda x: x["score"], reverse=self.mode == "max")
        else:
            history.sort(key=lambda x: x["step"], reverse=True)
        if item not in history[:self.keep]:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / name
        temp = path.with_suffix(".tmp")
        try:
            torch.save(self.model.state_dict(), temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        self.history = history[:self.keep]
        self.best = self.history[0]["score"]
        for old in history[self.keep:]:
            file = old["file"]
            if Path(file).name == file and file.startswith(f"{label}_{self.owner}_"):
                (self.directory / file).unlink(missing_ok=True)
        self.signal("model_saved", path=str(path), step=step, score=score)

    def state_dict(self):
        return dict(owner=self.owner, history=self.history, best=self.best)

    def load_state_dict(self, state):
        self.owner = state["owner"]
        self.history = list(state["history"])
        self.best = state["best"]
