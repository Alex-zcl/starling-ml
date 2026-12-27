"""Универсальный менеджер фаз поверх глобального RunManager."""

import torch.distributed as dist

from ...core.module import Module
from ...distributed import global_any
from ...core.validation import count


class PhaseManager(Module):
    """Управляет train/validation-переходами, не считая optimizer steps."""

    # Счётчики согласованы на общей границе шага.
    checkpoint_scope = "shared"

    def setup(
        self,
        validate_every=0,
        validate_at_start=False,
        validate_at_end=True,
        train="train",
        validation="validation",
        run_step="run.step",
        finish_requested="run.finish_requested",
        run_stop="run.stop",
        name="phase.name",
        index="phase.index",
        step="phase.step",
        cycle="phase.cycle",
        due="phase.due",
        legacy_phase="run.phase",
        legacy_validation_index="run.validation_index",
        legacy_validation_due="run.validation_due",
    ):
        self.validate_every = 0 if validate_every is None else count(validate_every)
        self.validate_at_start = bool(validate_at_start)
        self.validate_at_end = bool(validate_at_end)
        self.train, self.validation = train, validation
        self.run_step_key = run_step
        self.finish_requested_key = finish_requested
        self.run_stop_key = run_stop
        self.name_key, self.index_key = name, index
        self.step_key, self.cycle_key, self.due_key = step, cycle, due
        self.legacy_phase_key = legacy_phase
        self.legacy_validation_index_key = legacy_validation_index
        self.legacy_validation_due_key = legacy_validation_due
        self.completed = False
        self.restored = False
        self.pending_step = False
        self.closing = False

        self.context[name] = train
        self.context[index] = 0
        self.context[step] = 0
        self.context[cycle] = 0
        self.context[due] = False
        self.context[legacy_phase] = train
        self.context[legacy_validation_index] = 0
        self.context[legacy_validation_due] = False

    def __call__(self):
        """В штатном pipeline проверяем фазу до чтения следующего train-батча."""
        self._check_train()

    def _check_train(self):
        if self.context[self.due_key]:
            raise RuntimeError("Валидация не завершена. Проверьте блок phase_completed.")

    def reaction(self, signal, source=None, **payload):
        if signal == "run_started":
            self._start_run()
            if dist.is_initialized() and not self.completed and not self.context[self.due_key]:
                self._after_signals(self._advance)
        elif self.completed:
            return
        elif signal in {"step_finalized", "step_skipped"} and dist.is_initialized():
            # Запрос мог прийти уже после решения о валидации. Все процессы
            # проверяют очередь до чтения следующего батча, даже при пропуске.
            self._after_signals(self._advance)
        elif signal == "run_step_end":
            self._train_step()
        elif signal in {"phase_completed", "validation_completed"}:
            phase = payload.get("phase", self.validation)
            if phase != self.validation or not self.context[self.due_key] or self.closing:
                raise ValueError(f"Нельзя завершить неактивную фазу {phase}")
            self._finish_validation()
        elif signal == "run_finish_requested":
            # Локальный запрос в DDP ждёт общей границы шага или валидации.
            if (not dist.is_initialized() and not self.pending_step
                    and not self.closing and not self.context[self.due_key]):
                self._advance()
        elif signal == "phase_batch_completed":
            phase = payload.get("phase", self.context[self.name_key])
            if phase == self.context[self.name_key]:
                self._count_step(phase)

    def _start_run(self):
        if self.context[self.run_stop_key]:
            return
        if self.context[self.finish_requested_key]:
            self._complete_all()
        elif self.restored and not self.completed:
            # При продолжении активного окна phase_started обнулил бы восстановленные метрики.
            self.signal("run_resumed", step=self.context[self.run_step_key])
        elif not self.restored and self.validate_at_start:
            self._start_validation()
        else:
            self._start_train()

    def _count_step(self, phase):
        self.context[self.step_key] += 1
        self.signal(
            "phase_step_end",
            phase=phase,
            step=self.context[self.step_key],
            cycle=self.context[self.cycle_key],
            run_step=self.context[self.run_step_key],
        )

    def _train_step(self):
        self._check_train()
        self.pending_step = True
        self._count_step(self.train)
        self.signal("train_step_end", step=self.context[self.run_step_key], phase=self.train)
        # Даём расписаниям и обработчикам шага завершить работу до перехода.
        self._after_signals(self._advance)

    def _finish_requested(self):
        requested = self.context[self.finish_requested_key]
        finishing = global_any(requested)
        if finishing and not requested:
            self.signal("stop_requested", reason="distributed")
        return finishing

    def _advance(self):
        step = self.context[self.run_step_key]
        finishing = self._finish_requested()
        if not self.pending_step:
            if not finishing:
                return
            # После валидации новое окно ещё пусто. Повторный обход не нужен.
            if not self.context[self.step_key]:
                self._complete_all()
                return
        periodic = self.validate_every > 0 and step % self.validate_every == 0
        validate = step > 0 and (periodic or (finishing and self.validate_at_end))
        if not validate and not finishing:
            self._finalize_step()
            return

        self.closing = True
        if self.context[self.step_key]:
            self.signal(
                "phase_ended",
                phase=self.train,
                step=self.context[self.step_key],
                cycle=self.context[self.cycle_key],
            )
        self._after_signals(self._start_validation if validate else self._complete_all)

    def _set_phase(self, name):
        self.closing = False
        self.context[self.name_key] = self.context[self.legacy_phase_key] = name
        self.context[self.due_key] = self.context[self.legacy_validation_due_key] = (
            name == self.validation
        )
        self.context[self.step_key] = 0

    def _start_validation(self):
        # На старте ещё нет обучающего окна, которое нужно завершать.
        self._set_phase(self.validation)
        index = self.context[self.legacy_validation_index_key] + 1
        self.context[self.index_key] = index
        self.signal(
            "phase_started", phase=self.validation, index=index, cycle=self.context[self.cycle_key]
        )
        self.signal(
            "validation_start", step=self.context[self.run_step_key], validation_index=index
        )

    def _finish_validation(self):
        self.closing = True
        index = self.context[self.index_key]
        self.context[self.legacy_validation_index_key] = index
        self.signal(
            "phase_ended",
            phase=self.validation,
            step=self.context[self.step_key],
            index=index,
            cycle=self.context[self.cycle_key],
        )
        self.signal("validation_end", step=self.context[self.run_step_key], validation_index=index)
        # metrics_ready может породить stop_requested. Читаем решение только после них.
        self._after_signals(self._after_validation)

    def _after_validation(self):
        if self._finish_requested():
            self._complete_all()
        else:
            self.context[self.cycle_key] += 1
            self._start_train()
            self.signal(
                "train_resume",
                step=self.context[self.run_step_key],
                cycle=self.context[self.cycle_key],
            )
            self._after_signals(self._finalize_step)

    def _start_train(self):
        self.completed = False
        self._set_phase(self.train)
        self.signal(
            "phase_started",
            phase=self.train,
            index=self.context[self.index_key],
            cycle=self.context[self.cycle_key],
        )

    def _finalize_step(self):
        # Стартовая валидация не создаёт лишний логический шаг.
        if self.pending_step:
            self.pending_step = False
            self.signal("step_finalized", step=self.context[self.run_step_key])

    def _complete_all(self):
        self.completed = True
        self._set_phase("finished")
        self._finalize_step()
        self.signal("phases_completed", step=self.context[self.run_step_key])

    def checkpoint_ready(self):
        return not self.pending_step and not self.context[self.due_key]

    def state_dict(self):
        keys = (
            self.name_key,
            self.index_key,
            self.step_key,
            self.cycle_key,
            self.due_key,
            self.legacy_phase_key,
            self.legacy_validation_index_key,
            self.legacy_validation_due_key,
        )
        return {key: self.context[key] for key in keys}

    def load_state_dict(self, state):
        for key, value in state.items():
            self.context[key] = value
        self.restored = True
        self.completed = self.context[self.name_key] == "finished"
