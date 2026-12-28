"""Оптимизация с явной политикой accumulation и сохраняемым состоянием."""

import warnings
import torch
import torch.distributed as dist
from ..core.module import Module
from ..core.validation import count
from ..distributed import collective_device, global_all, global_mean
from ..ops.objectives import objective_for, stable


class OptimizationManager(Module):
    # Имя аргумента setup, который указывает на обучаемую сеть.
    ddp_model_arg = "model"

    def setup(
        self,
        model,
        loss="train.loss",
        optimizer="adam",
        lr=1e-3,
        weight_decay=0.0,
        momentum=0.9,
        accumulation=1,
        accumulation_mode="exact",
        normalizer=None,
        amp=False,
        clip_grad_norm=None,
        fail_on_nonfinite=True,
        fail_on_missing_grad=True,
        prefix="optim.main",
        partial="error",
        distributed=True,
        parameter_groups=None,
        step_loss=None,
        **optimizer_kwargs,
    ):
        self.model, self.loss, self.prefix = model, loss, prefix
        self.step_loss = step_loss
        self.accumulation = count(accumulation, minimum=1)
        if accumulation_mode not in {"exact", "micro_mean"} or partial not in {
            "error",
            "drop",
            "flush",
        }:
            raise ValueError("Invalid accumulation configuration")
        self.accumulation_mode, self.normalizer, self.partial = (
            accumulation_mode,
            normalizer,
            partial,
        )
        self.distributed = distributed
        self.amp = bool(amp)
        self.clip_grad_norm, self.fail_on_nonfinite = clip_grad_norm, fail_on_nonfinite
        self.fail_on_missing_grad = fail_on_missing_grad
        if hasattr(optimizer, "step") and not isinstance(optimizer, type):
            self.optimizer = optimizer
        else:
            cls = self._optimizer_class(optimizer)
            kwargs = dict(lr=lr, weight_decay=weight_decay, **optimizer_kwargs)
            if cls is torch.optim.SGD:
                kwargs["momentum"] = momentum
            parameters = model.parameters()
            if parameter_groups is not None:
                # Параметр принадлежит ровно одной группе; regex не используется скрыто.
                # Имена в конфиге остаются такими же, как до обёртки DDP.
                raw = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
                named = dict(raw.named_parameters())
                used = set()
                parameters = []
                for spec in parameter_groups:
                    names = spec["names"]
                    if len(names) != len(set(names)) or used.intersection(names):
                        raise ValueError("Duplicate optimizer parameter")
                    used.update(names)
                    parameters.append(
                        dict(
                            params=[named[n] for n in names],
                            **{k: v for k, v in spec.items() if k != "names"},
                        )
                    )
                # Несколько оптимизаторов могут делить модель. Показываем, что останется вне этой группы.
                missing = [n for n, p in named.items() if p.requires_grad and n not in used]
                if missing:
                    warnings.warn(f"Параметры вне оптимизатора {prefix}: {missing}", stacklevel=2)
            self.optimizer = cls(parameters, **kwargs)
        device = next(model.parameters()).device.type
        self.scaler = torch.amp.GradScaler(device, enabled=self.amp)
        self.micro_step = 0
        self.optimizer_step = 0
        self.pending_count = 0
        self.pending = None
        self.optimizer.zero_grad(set_to_none=True)
        for name, value in dict(
            optimizer=self.optimizer,
            did_step=False,
            step=0,
            micro_step=0,
            grad_norm=0.0,
            skipped=False,
        ).items():
            self.context[f"{prefix}.{name}"] = value

    @staticmethod
    def _optimizer_class(name):
        if callable(name) and not isinstance(name, str):
            return name
        classes = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
        if name.lower() not in classes:
            raise ValueError(f"Unknown optimizer: {name}")
        return classes[name.lower()]

    def _parameters(self):
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    def _checks(self, *flags):
        # Одна редукция для всех условий, известных на этой границе.
        if not self.distributed or not dist.is_initialized():
            return flags
        return global_all(torch.tensor(flags, device=collective_device())).tolist()

    def _clear_window(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.pending = None
        self.pending_count = 0

    def _valid_loss(self, loss, *, require_grad=True):
        scalar = isinstance(loss, torch.Tensor) and loss.numel() == 1
        scalar, attached, finite = self._checks(
            scalar, scalar and loss.requires_grad, scalar and bool(torch.isfinite(loss).all())
        )
        if not scalar:
            raise ValueError("Optimization requires scalar tensor loss")
        if require_grad and not attached:
            raise RuntimeError("Loss is detached from optimizer parameters")
        # Даже при конечной производной NaN в значении отменяет всё окно.
        if finite:
            return True
        self._clear_window()
        self.context[f"{self.prefix}.skipped"] = True
        if self.fail_on_nonfinite:
            raise FloatingPointError("Non-finite loss")
        return False

    def __call__(self):
        self.context[f"{self.prefix}.did_step"] = False
        self.context[f"{self.prefix}.skipped"] = False
        loss = self.context[self.loss]
        if not self._valid_loss(loss):
            return
        self.micro_step += 1
        self.pending_count += 1
        self.context[f"{self.prefix}.micro_step"] = self.micro_step
        if self.accumulation_mode == "exact":
            den = self.context[self.normalizer] if self.normalizer is not None else None
            objective = objective_for(loss, den)
            self.pending = objective if self.pending is None else self.pending.merge(objective)
        else:
            # В этом режиме backward идёт сразу. Для журнала достаточно суммы без графа.
            value = stable(loss.detach())
            self.pending = value if self.pending is None else self.pending + value
            self.scaler.scale(loss / self.accumulation).backward()
        if self.pending_count == self.accumulation:
            self._step()

    def _step(self):
        if not self.pending_count:
            return
        if self.accumulation_mode == "exact":
            loss = self.pending.value(distributed=self.distributed)
        else:
            loss = self.pending / self.pending_count
            if self.distributed:
                loss = global_mean(loss)
        if not self._valid_loss(loss, require_grad=self.accumulation_mode == "exact"):
            return
        if self.accumulation_mode == "exact":
            self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        parameters = self._parameters()
        norms = [p.grad.detach().float().norm() for p in parameters if p.grad is not None]
        norm = torch.stack(norms).norm() if norms else torch.tensor(0.0)
        # Все участники решают, можно ли менять параметры, до первого step().
        has_grad, finite = self._checks(bool(norms), bool(torch.isfinite(norm)))
        if not has_grad and self.fail_on_missing_grad:
            raise RuntimeError("Loss has no gradients for optimizer parameters")
        self.context[f"{self.prefix}.grad_norm"] = float(norm.cpu())
        if not finite and self.fail_on_nonfinite:
            raise FloatingPointError("Non-finite gradient norm")
        skipped = not finite or not has_grad
        if not skipped:
            if self.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(parameters, float(self.clip_grad_norm))
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif self.amp:
            # При локальном переполнении даже процессы с конечными градиентами
            # пропускают обновление и используют одинаковый следующий масштаб.
            scale = self.scaler.get_scale()
            if not finite:
                scale *= self.scaler.get_backoff_factor()
            self.scaler.update(new_scale=scale)
            if not finite:
                # Ручная смена масштаба не сбрасывает серию успешных шагов.
                state = self.scaler.state_dict()
                state["_growth_tracker"] = 0
                self.scaler.load_state_dict(state)
        self._clear_window()
        self.context[f"{self.prefix}.skipped"] = skipped
        self.context[f"{self.prefix}.did_step"] = not skipped
        if not skipped:
            if self.step_loss:
                self.context[self.step_loss] = loss.detach()
            self.optimizer_step += 1
            self.context[f"{self.prefix}.step"] = self.optimizer_step
            self.signal("optimizer_step", optimizer=self.prefix, step=self.optimizer_step)

    def reaction(self, signal, source=None, **payload):
        if signal == "flush_optimization" and payload.get("optimizer", self.prefix) == self.prefix:
            if self.pending_count:
                if self.partial == "error":
                    raise RuntimeError("Incomplete accumulation window")
                if self.partial == "drop":
                    self._clear_window()
                    self.context[f"{self.prefix}.did_step"] = False
                else:
                    if self.accumulation_mode == "micro_mean":
                        for p in self._parameters():
                            if p.grad is not None:
                                p.grad.mul_(self.accumulation / self.pending_count)
                    self._step()
        if signal == "run_end":
            self.check_finished()

    def check_finished(self):
        # Ручной pipeline может вовсе не отправить run_end. Лишний шаг автоматически не делаем.
        if self.pending_count:
            raise RuntimeError(
                "Incomplete accumulation window. Send flush_optimization before run_end"
            )

    def checkpoint_ready(self):
        return self.pending_count == 0

    def state_dict(self):
        if self.pending_count:
            raise RuntimeError(
                "Checkpoint only at optimizer boundary; flush or drop pending accumulation first"
            )
        return dict(
            optimizer=self.optimizer.state_dict(),
            scaler=self.scaler.state_dict(),
            micro_step=self.micro_step,
            optimizer_step=self.optimizer_step,
        )

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.micro_step = state["micro_step"]
        self.optimizer_step = state["optimizer_step"]
        self.pending = None
        self.pending_count = 0
        self.context[f"{self.prefix}.micro_step"] = self.micro_step
        self.context[f"{self.prefix}.step"] = self.optimizer_step
        self.context[f"{self.prefix}.did_step"] = False


class Adam(Module):
    """Legacy convenience adapter; полноценный путь использует OptimizationManager."""

    ddp_model_arg = "model"

    def setup(self, model, lr=1e-3, loss="train.loss", weight_decay=0.0):
        # Старый контракт имел один ключ optimizer.instance, поэтому оставляем компактный путь.
        self.loss = loss
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.context["optimizer.instance"] = self.optimizer

    def __call__(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.context[self.loss].backward()
        self.optimizer.step()

    def reaction(self, *args, **kwargs):
        pass

    def state_dict(self):
        return {"optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
