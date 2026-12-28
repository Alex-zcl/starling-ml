"""Явный журнал ClearML. Подключение к Task отделено от восстановления обучения."""

from pathlib import Path

from ..checkpoint.rng import preserve_rng
from ..core.module import Module
from ..distributed import is_main_process
from ..ops.tensors import scalar


class ClearMLLogger(Module):
    """Только главный процесс ведёт журнал и при необходимости отправляет артефакты."""

    checkpoint_scope = "none"

    def setup(
        self,
        project_name=None,
        task_name=None,
        scalars=None,
        phase_scalars=None,
        signals=("train_step_end", "metrics_ready"),
        step_key="run.step",
        enabled=True,
        auto_connect_tensorboard=False,
        task=None,
        task_id=None,
        upload_models=False,
        upload_checkpoints=False,
    ):
        self.scalars = dict(scalars or {})
        self.phase_scalars = {
            phase: dict(values) for phase, values in (phase_scalars or {}).items()
        }
        self.signals = set(signals)
        self.step_key = step_key
        self.enabled = bool(enabled) and is_main_process()
        self.uploads = {"model_saved": upload_models, "checkpoint_saved": upload_checkpoints}
        self.task = None
        self.owned = False
        if not self.enabled:
            return
        if task is not None and task_id is not None:
            raise ValueError("Укажите либо task, либо task_id")
        # Живой Task допустим при прямом вызове. Через конфиг передаём только ID.
        with preserve_rng():
            if task is None:
                try:
                    from clearml import Task
                except ImportError as exc:
                    raise ImportError("ClearMLLogger requires clearml") from exc
                if task_id is not None:
                    task = Task.get_task(task_id=task_id)
                else:
                    # Явные итерации уже содержат полный шаг, смещение SDK не нужно.
                    task = Task.init(
                        project_name=project_name,
                        task_name=task_name,
                        reuse_last_task_id=False,
                        auto_connect_frameworks={
                            "pytorch": False, "tensorboard": auto_connect_tensorboard,
                            "pytorch_lightning": False,
                        },
                    )
                    self.owned = True
            self.task = task
            self.logger = task.get_logger()

    def reaction(self, signal, source=None, **payload):
        if not self.enabled:
            return
        if signal in self.signals:
            with preserve_rng():
                self._write(payload.get("phase"))
        if self.uploads.get(signal):
            # К следующей ротации SDK уже должен закончить чтение файлов.
            with preserve_rng():
                self.task.upload_artifact(
                    name=f"{source}_{payload['step']}",
                    artifact_object=Path(payload["path"]),
                    wait_on_upload=True,
                )

    def close(self):
        # run_end может породить ещё один checkpoint_saved. Закрываемся вместе с Engine.
        resource = getattr(self, "task", None)
        if resource is not None:
            self.task = None
            self.enabled = False
            if getattr(self, "owned", True):
                with preserve_rng():
                    resource.close()

    def _write(self, phase=None):
        step = int(self.context.get(self.step_key, 0))
        selected = self.phase_scalars.get(phase, self.scalars)
        for tag, key in selected.items():
            value = self.context.get(key)
            if value is None:
                continue
            if phase in self.phase_scalars:
                tag = f"{phase}/{tag}"
            title, _, series = tag.partition("/")
            if not series:
                title, series = "scalars", title
            self.logger.report_scalar(
                title=title,
                series=series,
                value=scalar(value),
                iteration=step,
            )
