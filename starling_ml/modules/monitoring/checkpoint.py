"""Сохранение полного состояния; загрузка выполняется после всех setup."""

from ...core.module import Module


# Эти события приходят до согласования счётчиков, метрик и состояния контроллеров.
EARLY_SIGNALS = {
    "optimizer_step",
    "step_completed",
    "run_step_end",
    "train_step_end",
    "phase_step_end",
    "phase_completed",
    "phase_ended",
    "metrics_ready",
    "validation_end",
}


class Checkpoint(Module):
    def setup(
        self,
        path,
        model=None,
        optimizer=None,
        step_key="run.step",
        signal="run_end",
        full_state=True,
    ):
        if full_state and signal in EARLY_SIGNALS:
            raise ValueError("Сохраняйте полный эксперимент на step_finalized или run_end")
        self.path, self.model, self.optimizer = str(path), model, optimizer
        self.step_key, self.listen_signal, self.full_state = step_key, signal, full_state

    def reaction(self, signal, source=None, **payload):
        if signal != self.listen_signal:
            return
        import torch
        import torch.distributed as dist
        from pathlib import Path

        step = int(self.context.get(self.step_key, 0))
        rank = dist.get_rank() if dist.is_initialized() else 0
        if dist.is_initialized() and dist.get_world_size() > 1 and "{rank}" not in self.path:
            raise ValueError(
                "Distributed checkpoint path must contain {rank} for per-rank RNG/data state"
            )
        path = self.path.format(step=step, rank=rank)
        if self.full_state:
            from ...checkpoint import save_rank_snapshot

            # Сохраняем шаблон rank для проверки имени в распределённом режиме.
            save_rank_snapshot(self._snapshot(), self.path.format(step=step, rank="{rank}"))
        else:
            if self.model is None:
                raise ValueError("Weights-only checkpoint requires model")
            state = dict(model=self.model.state_dict(), step=step)
            if self.optimizer is not None:
                state["optimizer"] = self.optimizer.state_dict()
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, path)


class LoadCheckpoint(Module):
    restores_state = True
    checkpoint_scope = "none"

    def setup(self, path):
        self.path = str(path)

    def ready(self):
        self._after_ready(self._load)

    def _load(self):
        from ...checkpoint import read_checkpoint, restore_rng
        from ...checkpoint.compatibility import compatible_state
        from ...checkpoint.storage import rank, resolve

        path = resolve(self.path.format(rank=rank()))
        state = read_checkpoint(path)
        self._restore(compatible_state(state, path, self._source_config()))
        restore_rng(state)
        step = state.get("manifest", {}).get("step", state["modules"].get("run", {}).get("run.step"))
        self.signal("checkpoint_loaded", path=str(path), step=step)
        restore_rng(state)


class CheckpointManager(Module):
    """Один план аварийных снимков на эксперимент."""

    checkpoint_scope = "shared"

    def setup(self, directory, every_steps=None, every_minutes=None, keep=2,
              save_on_exit=True, step_key="run.step"):
        from math import isfinite
        from pathlib import Path
        from time import monotonic
        from uuid import uuid4

        from ...core.validation import count
        from ...distributed import is_main_process

        self.directory = Path(directory)
        self.step_key = step_key
        self.every = count(every_steps, 1) if every_steps is not None else None
        self.keep = count(keep, 1)
        if every_minutes is not None and (not isfinite(every_minutes) or every_minutes <= 0):
            raise ValueError("every_minutes должен быть положительным")
        self.interval = every_minutes and every_minutes * 60
        self.on_exit = save_on_exit
        self.clock = monotonic
        self.last_time = self.clock() if is_main_process() else None
        self.identity = uuid4().hex
        self.requested = self.ending = self.queued = False
        self.last_step = None
        self.interrupted = False
        self.handlers = {}

    def ready(self):
        import signal
        import threading

        if threading.current_thread() is threading.main_thread():
            for kind in (signal.SIGINT, signal.SIGTERM):
                self.handlers[kind] = signal.signal(kind, self._interrupt)

    def _interrupt(self, signum, frame):
        # В обработчике ОС нельзя входить в DDP или писать файлы.
        self.interrupted = True

    def close(self):
        import signal

        for kind, handler in getattr(self, "handlers", {}).items():
            signal.signal(kind, handler)
        self.handlers = {}

    def state_dict(self):
        return {"experiment_id": self.identity}

    def load_state_dict(self, state):
        self.identity = state["experiment_id"]

    def reaction(self, signal, source=None, **payload):
        if signal == "checkpoint_requested":
            self.requested = True
        if signal == "step_skipped":
            # Пропуск не меняет счётчик. Запрос снимка ждёт успешного шага.
            self._after_settled(self._skipped)
        if signal in ("step_finalized", "run_end"):
            self.ending |= signal == "run_end"
            if not self.queued:
                self.queued = True
                self._after_settled(self._save)

    def _skipped(self):
        from ...distributed import global_any

        if global_any(self.interrupted) and not global_any(not self._checkpoint_ready()):
            self.signal("run_interrupted")

    def _save(self):
        from ...checkpoint.storage import save_v2
        from ...distributed import global_any, is_main_process

        self.queued = False
        step = int(self.context[self.step_key])
        stopping = global_any(self.interrupted)
        due = self.requested or stopping or (self.ending and self.on_exit)
        if is_main_process():
            due |= bool(self.every and step > 0 and step % self.every == 0)
            due |= bool(self.interval and self.clock() - self.last_time >= self.interval)
        if not global_any(due) or self.last_step == step:
            return
        if global_any(not self._checkpoint_ready()):
            # Даже если генератор готов, дискриминатор может ещё копить градиенты.
            self.requested = True
            return

        path = save_v2(self._snapshot, self._scopes, self.directory / f"step_{step}",
                       step, self._source_config(), experiment_id=self.identity, keep=self.keep)
        self.last_step = step
        self.requested = False
        if is_main_process():
            self.last_time = self.clock()
        self.signal("checkpoint_saved", step=step, path=str(path))
        if stopping and not self.ending:
            self.signal("run_interrupted")
