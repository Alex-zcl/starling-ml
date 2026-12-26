"""Стандартные конфиги — свежие Python-словари, редактируемые перед Engine."""

from functools import partial

from .recipes import add as add_module, special_config


_BASIC = (
    "segmentation",
    "segmentation3d",
    "multilabel",
    "classification",
    "regression",
    "language_model",
    "diffusion",
    "contrastive",
    "distillation",
    "rl_bandit",
)

_SPECIAL = (
    "weighted_segmentation",
    "segmentation_validation",
    "gan",
    "detection",
    "instance_segmentation",
)


STANDARD_CONFIGS = _BASIC + _SPECIAL
_FACTORY = "starling_ml.modules.processing.runtime.ObjectFactory"


def get_config(task="segmentation", *, max_steps=3, seed=42, device="cpu"):
    """Маленькие synthetic recipes для проверки wiring, не pretrained pipelines."""
    if task in _SPECIAL:
        return special_config(task, max_steps=max_steps, seed=seed, device=device)
    if task not in _BASIC:
        raise ValueError(f"Unknown recipe {task}. Choose from {STANDARD_CONFIGS}")
    config = dict(
        constants=dict(max_steps=max_steps, seed=seed, device=device),
        modules={},
        contracts={},
        pipeline=[],
    )

    # Все рецепты собирают те же два словаря модулей и контрактов.
    add = partial(add_module, config)

    _data(task, add)
    options = _model(task, add)
    body = _forward(task, add)
    _losses(task, add, body, options)
    _training(config, add, body)
    return config


def _data(task, add):
    """Источник данных объявляет выходы до сборки модели."""
    add("seed", "starling_ml.modules.processing.runtime.Seed", dict(seed="$const:seed"))
    dataset_task = "classification" if task == "rl_bandit" else task
    spatial = [4, 4, 4] if task == "segmentation3d" else [8, 8]
    add(
        "dataset",
        _FACTORY,
        dict(
            factory="starling_ml.modules.data.general.SyntheticDataset",
            output="data.dataset",
            kwargs=dict(task=dataset_task, spatial=spatial, seed="$const:seed"),
        ),
        creates=["data.dataset"],
    )
    add(
        "batch",
        "starling_ml.modules.data.general.BatchSource",
        dict(
            dataset="$ctx:data.dataset",
            outputs={"batch.input": "input", "batch.target": "target"},
            batch_size=4,
            seed="$const:seed",
        ),
        reads=["data.dataset"],
        creates=["batch.input", "batch.target"],
    )


def _model(task, add):
    """Подготовка модели отделена от forward, чтобы допускать подмену и DDP."""
    architecture = "MLP"
    model_options = dict(
        in_features=4,
        out_features=3
        if task in {"classification", "rl_bandit", "distillation"}
        else 4
        if task == "contrastive"
        else 1,
    )
    if task in {"segmentation", "segmentation3d", "multilabel"}:
        architecture, model_options = (
            "Segmenter",
            dict(classes=3, spatial_dims=3 if task == "segmentation3d" else 2),
        )
    elif task == "language_model":
        architecture, model_options = "CausalTokenModel", {}
    elif task == "diffusion":
        architecture, model_options = "NoisePredictor", {}
    add(
        "model",
        _FACTORY,
        dict(
            factory="starling_ml.modules.models.architectures." + architecture,
            output="model.raw",
            kwargs=model_options,
        ),
        creates=["model.raw"],
    )
    add(
        "device",
        "starling_ml.modules.processing.runtime.PrepareModel",
        dict(model="$ctx:model.raw", device="$const:device", output="model.instance"),
        reads=["model.raw"],
        mutates=["model.raw"],
        creates=["model.instance"],
    )
    for key in ("input", "target"):
        add(
            "move_" + key,
            "starling_ml.modules.processing.runtime.MoveToDevice",
            dict(input="batch." + key, device="$const:device"),
            reads=["batch." + key],
            updates=["batch." + key],
        )
    return model_options


def _forward(task, add):
    """Порядок вызовов остаётся виден в итоговом pipeline."""
    forward = dict(model="$ctx:model.instance", input="batch.input", output="model.output")
    forward_reads = ["model.instance", "batch.input"]
    body = [dict(call=n) for n in ("batch", "move_input", "move_target")]
    if task == "diffusion":
        add(
            "noise",
            "starling_ml.modules.tasks.DiffusionNoise",
            dict(input="batch.input"),
            reads=["batch.input"],
            creates=["batch.noisy", "batch.timesteps", "batch.noise_target"],
        )
        body.append(dict(call="noise"))
        forward.pop("input")
        forward["inputs"] = dict(sample="batch.noisy", timesteps="batch.timesteps")
        forward_reads = ["model.instance", "batch.noisy", "batch.timesteps"]
    add(
        "forward",
        "starling_ml.modules.forward.Forward",
        forward,
        reads=forward_reads,
        mutates=["model.instance"],
        creates=["model.output"],
    )
    body.append(dict(call="forward"))
    return body


def _losses(task, add, body, model_options):
    """Специальные задачи добавляют свои входы перед вызовом loss."""
    loss_cls = "CrossEntropy"
    segmentation = task in {"segmentation", "segmentation3d", "multilabel"}
    output = "loss.pointwise" if segmentation else "train.loss"
    loss = dict(prediction="model.output", target="batch.target", output=output)
    reads = ["model.output", "batch.target"]
    if task == "multilabel":
        loss_cls = "BCEWithLogits"
    elif task in {"regression", "diffusion"}:
        loss_cls = "MSELoss"
        if task == "diffusion":
            loss["target"] = "batch.noise_target"
            reads = ["model.output", "batch.noise_target"]
    elif task == "language_model":
        loss["class_dim"] = -1
    if task == "distillation":
        add(
            "teacher",
            _FACTORY,
            dict(
                factory="starling_ml.modules.models.architectures.MLP",
                output="teacher.raw",
                kwargs=dict(model_options),
            ),
            creates=["teacher.raw"],
        )
        add(
            "teacher_device",
            "starling_ml.modules.processing.runtime.PrepareModel",
            dict(model="$ctx:teacher.raw", device="$const:device", output="teacher.instance"),
            reads=["teacher.raw"],
            mutates=["teacher.raw"],
            creates=["teacher.instance"],
        )
        add(
            "teacher_forward",
            "starling_ml.modules.forward.Forward",
            dict(
                model="$ctx:teacher.instance",
                input="batch.input",
                output="teacher.output",
                training=False,
            ),
            reads=["teacher.instance", "batch.input"],
            mutates=["teacher.instance"],
            creates=["teacher.output"],
        )
        add(
            "loss",
            "starling_ml.modules.tasks.DistillationLoss",
            dict(student="model.output", teacher="teacher.output", output="train.loss"),
            reads=["model.output", "teacher.output"],
            creates=["train.loss"],
        )
        body.append(dict(call="teacher_forward"))
    elif task == "contrastive":
        add(
            "augment",
            "starling_ml.modules.processing.runtime.AddNoise",
            dict(input="batch.input", output="batch.second", scale=0.1),
            reads=["batch.input"],
            creates=["batch.second"],
        )
        add(
            "second_forward",
            "starling_ml.modules.forward.Forward",
            dict(model="$ctx:model.instance", input="batch.second", output="model.second"),
            reads=["model.instance", "batch.second"],
            mutates=["model.instance"],
            creates=["model.second"],
        )
        add(
            "loss",
            "starling_ml.modules.tasks.ContrastiveLoss",
            dict(first="model.output", second="model.second", output="train.loss"),
            reads=["model.output", "model.second"],
            creates=["train.loss"],
        )
        body += [dict(call="augment"), dict(call="second_forward")]
    elif task == "rl_bandit":
        add(
            "action",
            "starling_ml.modules.tasks.CategoricalAction",
            dict(logits="model.output"),
            reads=["model.output"],
            creates=["rl.action", "rl.log_probability", "rl.entropy"],
        )
        add(
            "reward",
            "starling_ml.modules.tasks.BanditReward",
            dict(action="rl.action", target="batch.target"),
            reads=["rl.action", "batch.target"],
            creates=["rl.reward"],
        )
        add(
            "loss",
            "starling_ml.modules.tasks.PolicyLoss",
            dict(log_probability="rl.log_probability", advantage="rl.reward", entropy="rl.entropy"),
            reads=["rl.log_probability", "rl.reward", "rl.entropy"],
            creates=["train.loss"],
        )
        body += [dict(call="action"), dict(call="reward")]
    else:
        add(
            "loss",
            "starling_ml.modules.losses.basic." + loss_cls,
            loss,
            reads=reads,
            creates=[output],
        )
    body.append(dict(call="loss"))
    if segmentation:
        # Каждый loss отвечает за свои веса. Mixer смешивает готовые значения.
        add(
            "dice",
            "starling_ml.modules.losses.overlap.DiceLoss",
            dict(
                prediction="model.output",
                target="batch.target",
                output="loss.dice",
                mode="multilabel" if task == "multilabel" else "multiclass",
                empty_target="false_positive",
            ),
            reads=["model.output", "batch.target"],
            creates=["loss.dice"],
        )
        add(
            "mix",
            "starling_ml.modules.losses.combine.LossMixer",
            dict(terms=[dict(loss="loss.pointwise"), dict(loss="loss.dice")]),
            reads=["loss.pointwise", "loss.dice"],
            creates=["train.loss"],
        )
        body += [dict(call="dice"), dict(call="mix")]


def _training(config, add, body):
    """Один завершённый шаг оптимизатора даёт один сигнал step_completed."""
    optim_keys = [
        "optim.main." + k
        for k in ("optimizer", "did_step", "step", "micro_step", "grad_norm", "skipped")
    ]
    add(
        "optimizer",
        "starling_ml.modules.optimization.OptimizationManager",
        dict(model="$ctx:model.instance", lr=0.001, step_loss="optim.main.loss"),
        reads=["model.instance", "train.loss"],
        mutates=["model.instance"],
        creates=optim_keys + ["optim.main.loss"],
    )
    # RunManager считает только глобальные optimizer steps и завершение запуска.
    add(
        "run",
        "starling_ml.modules.control.run.RunManager",
        dict(max_steps="$const:max_steps", defer_finish=True),
        creates=["run." + k for k in ("step", "status", "finish_requested", "stop")],
    )
    # PhaseManager владеет train/validation lifecycle. Legacy run.phase/validation_*
    # пока публикуются для совместимости пользовательских модулей версии 0.3.
    add(
        "phase",
        "starling_ml.modules.control.phase.PhaseManager",
        dict(validate_at_end=False),
        reads=["run.step", "run.finish_requested", "run.stop"],
        creates=[
            "phase.name",
            "phase.index",
            "phase.step",
            "phase.cycle",
            "phase.due",
            "run.phase",
            "run.validation_index",
            "run.validation_due",
        ],
    )
    body += [
        dict(call="optimizer"),
        dict(when=dict(condition="$ctx:optim.main.did_step", body=[dict(signal="step_completed")])),
    ]
    # Считаем только итерации подряд без шага. Длительность успешного запуска задаёт max_steps.
    body.insert(0, {"call": "phase"})
    config["pipeline"] = [
        {"signal": "run_started"},
        {
            "while": {
                "condition": "$ctx:run.stop",
                "equals": False,
                "progress": "$ctx:run.step",
                "max_stalled": 100000,
                "body": body,
            }
        },
    ]


def get_experiment_config(
    task="segmentation",
    *,
    monitoring="console",
    monitoring_options=None,
    **recipe_options,
):
    """Готовый experiment config: recipe плюс выбранные профили наблюдения.

    ``monitoring`` принимает имя или последовательность имён. Значение ``None``
    оставляет чистый recipe без логгеров. Более низкоуровневый эквивалент —
    ``compose(recipe(...), monitoring_profile(...))``.
    """

    config = get_config(task, **recipe_options)
    if monitoring is None or monitoring is False:
        return config
    profiles = (monitoring,) if isinstance(monitoring, str) else tuple(monitoring)
    from .composition import compose
    from .monitoring import monitoring_profile

    profile_options = dict(monitoring_options or {})
    scalars = {"loss": "optim.main.loss", "grad_norm": "optim.main.grad_norm"}
    profile_options.setdefault("scalars", scalars)
    if task == "segmentation_validation":
        scalars["dice"] = "metrics.train.dice_mean"
        profile_options.setdefault(
            "phase_scalars",
            {
                "train": scalars,
                "validation": {
                    "loss": "metrics.validation.loss",
                    "last_batch_loss": "validation.loss",
                    "dice": "metrics.validation.dice_mean",
                    "iou": "metrics.validation.iou_mean",
                },
            },
        )
    return compose(config, monitoring_profile(*profiles, **profile_options))
