"""Объяснимый preflight: диагностика не меняет конфигурацию или pipeline."""

from dataclasses import dataclass, field
import importlib
import inspect
from collections.abc import Mapping
from .core.config import read_config
from .core.context import owners_of, readable_keys
from .core.validation import count, refs, setup_order, validate_steps


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    location: str
    message: str


@dataclass
class AnalysisReport:
    issues: list = field(default_factory=list)
    objectives: list = field(default_factory=list)
    setup_order: list = field(default_factory=list)
    owners: dict = field(default_factory=dict)

    @property
    def errors(self):
        return [item for item in self.issues if item.severity == "error"]

    @property
    def warnings(self):
        return [item for item in self.issues if item.severity == "warning"]

    @property
    def ok(self):
        return not self.errors

    def add(self, severity, code, location, message):
        self.issues.append(Issue(severity, code, location, message))

    def raise_for_errors(self):
        if self.errors:
            raise ValueError(str(self))
        return self

    def __str__(self):
        labels = {"error": "ОШИБКА", "warning": "ПРЕДУПРЕЖДЕНИЕ", "pending": "ПРОВЕРИТЬ"}
        lines = [
            f"Анализ конфигурации: ошибок {len(self.errors)}, предупреждений {len(self.warnings)}."
        ]
        lines += [f"[{labels[x.severity]} {x.code}] {x.location}: {x.message}" for x in self.issues]
        lines += ["Objective: " + text for text in self.objectives]
        return "\n".join(lines)


def _resolve_constants(value, constants):
    if isinstance(value, str) and value.startswith("$const:"):
        return constants.get(value[7:], value)
    if isinstance(value, Mapping):
        return {k: _resolve_constants(v, constants) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_resolve_constants(v, constants) for v in value]
    return value


def analyze_config(config, *, metadata=None, batch=None):
    """Три стадии: структура; metadata dataset; опубликованные runtime tensors.

    Импортирует классы для проверки signature, но не вызывает setup/forward и не
    потребляет dataloader. Пользовательские import paths должны быть доверенными.
    """
    report = AnalysisReport()
    add = report.add
    try:
        config = read_config(config)
    except Exception as exc:
        add("error", "CONFIG", "config", str(exc))
        return report
    return _analyze(config, metadata=metadata, batch=batch)


def _analyze(config, *, metadata=None, batch=None, check=True):
    """Движок передаёт уже прочитанный конфиг. Повторно его не копируем."""
    report = AnalysisReport()
    add = report.add
    allowed = {"constants", "modules", "contracts", "pipeline", "metadata"}
    for key in set(config) - allowed:
        add("error", "UNKNOWN_KEY", key, "Неизвестный раздел конфигурации.")
    for key in ("constants", "modules", "contracts", "metadata"):
        if key in config and not isinstance(config[key], Mapping):
            add("error", "MAPPING", key, "Ожидается словарь.")
    if report.errors:
        return report
    modules, contracts = config.get("modules", {}), config.get("contracts", {})
    constants = config.get("constants", {})
    if set(modules) != set(contracts):
        add("error", "CONTRACTS", "contracts", "Для каждого модуля нужен ровно один контракт.")
    for name, contract in contracts.items():
        if not isinstance(contract, Mapping):
            add("error", "CONTRACT", name, "Контракт должен быть словарём.")
            continue
        for kind, keys in contract.items():
            if kind not in {"creates", "reads", "updates", "mutates"}:
                add("error", "CONTRACT_KEY", name, f"Неизвестное право {kind}.")
            if not isinstance(keys, (list, tuple)) or not all(isinstance(k, str) for k in keys):
                add("error", "CONTRACT_KEYS", name, "Ключи контракта — список строк.")
                continue
    if report.errors:
        return report
    try:
        owners = report.owners = owners_of(contracts)
    except ValueError as exc:
        add("error", "DUPLICATE_OWNER", "contracts", str(exc))
        return report
    dependencies = {}
    weights = {}
    resolved = {}
    manager = None
    for name, spec in modules.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(spec, Mapping)
            or not isinstance(spec.get("class"), str)
            or not isinstance(spec.get("params", {}), Mapping)
        ):
            add(
                "error",
                "MODULE",
                f"modules.{name}",
                "Нужны строковое имя класса и словарь параметров.",
            )
            continue
        for key in set(spec) - {"class", "params"}:
            add("error", "MODULE_KEY", name, f"Неизвестный параметр модуля {key}.")
        params = _resolve_constants(spec.get("params", {}), constants)
        resolved[name] = params
        if spec["class"].endswith(".CheckpointManager"):
            if manager is not None:
                add("error", "DUPLICATE_CHECKPOINT", name, f"Уже задан CheckpointManager {manager}")
            manager = name
        contract = contracts.get(name, {})
        readable = readable_keys(contract)
        for key in readable - set(owners):
            add("error", "NO_OWNER", name, f"Никто не создаёт {key}.")
        inputs = list(refs(spec.get("params", {}), "$ctx:"))
        for key in inputs:
            if key not in readable:
                add("error", "SETUP_PERMISSION", name, f"Нет права читать $ctx:{key}.")
            if key not in owners:
                add("error", "SETUP_REFERENCE", name, f"Никто не создаёт $ctx:{key}.")
            elif owners[key] == name:
                add("error", "SETUP_SELF", f"modules.{name}.params", f"Модуль сам создаёт {key}.")
        dependencies[name] = {owners[k] for k in inputs if k in owners}
        for key in refs(spec.get("params", {}), "$const:"):
            if key not in constants:
                add("error", "CONSTANT", name, f"Неизвестная константа {key}.")
        if not check:
            continue
        try:
            path, kind = spec["class"].rsplit(".", 1)
            cls = getattr(importlib.import_module(path), kind)
            from .core.module import Module

            if not inspect.isclass(cls) or not issubclass(cls, Module):
                raise TypeError("class должен наследовать Module")
            bound = inspect.signature(cls.setup).bind(None, **params)
        except Exception as exc:
            add("error", "SETUP_SIGNATURE", f"modules.{name}", str(exc))
            continue
        try:
            _settings(report, name, kind, params)
            # Учитываем и значения по умолчанию, например выход Forward.
            if cls.__module__.startswith("starling_ml."):
                bound.apply_defaults()
                _runtime_references(report, name, kind, bound.arguments, contract, owners)
            if kind == "WeightProduct":
                weights[name] = {owners[k] for k in params["inputs"] if k in owners}
        except (TypeError, ValueError, KeyError) as exc:
            add("error", "PARAMETER_TYPE", f"modules.{name}.params", str(exc))

        if kind in {
            "Forward",
            "OptimizationManager",
            "ModelMode",
            "ModelToDevice",
            "PrepareModel",
            "DistributedModel",
            "HFForward",
            "HFGenerate",
        }:
            model = params.get("model")
            if (
                isinstance(model, str)
                and model.startswith("$ctx:")
                and model[5:] not in contract.get("mutates", [])
            ):
                add("warning", "MUTATES", name, "Модуль меняет модель. Объявите ключ в mutates.")

    try:
        report.setup_order = setup_order(dependencies)
    except ValueError as exc:
        add("error", "SETUP_CYCLE", "modules", str(exc))
    try:
        setup_order(weights)
    except ValueError as exc:
        add("error", "WEIGHT_CYCLE", "modules", str(exc))
    if report.errors:
        return report

    pipeline = config.get("pipeline", [])
    signals = validate_steps(_resolve_constants(pipeline, constants), modules, resolved, report)
    for key in refs(pipeline, "$ctx:"):
        if key not in owners:
            add("error", "PIPELINE_REFERENCE", "pipeline", f"Никто не создаёт {key}.")
    for key in refs(pipeline, "$const:"):
        if key not in constants:
            add("error", "CONSTANT", "pipeline", f"Неизвестная константа {key}.")
    if not check or report.errors:
        return report
    _recipe_checks(report, modules, resolved, signals)
    # Происхождение коэффициента прослеживается по владельцу context key.
    for name, params in resolved.items():
        sources = []
        for role in (
            "label_cost",
            "element_weight",
            "positive_cost",
            "negative_cost",
            "class_weight",
            "case_class_weight",
            "sample_weight",
            "present_weight",
            "empty_weight",
            "empty_cost",
        ):
            value = params.get(role)
            if value is None:
                continue
            if isinstance(value, str) and value in owners:
                producer = owners[value]
                origin = modules[producer]["class"].rsplit(".", 1)[-1]
                source_params = resolved.get(producer, {})
                detail = ""
                if origin == "DatasetWeights":
                    detail = f"; level={source_params.get('level', 'element')}; balance={source_params.get('balance', 'class')}; unit={('element' if source_params.get('level', 'element') == 'element' else source_params.get('unit', 'study'))}; gamma={source_params.get('gamma', 0.5)}"
                sources.append(f"{role} ← {producer} ({origin}{detail})")
            else:
                sources.append(f"{role} = {value!r}")
        if sources and ".losses." in modules[name]["class"]:
            report.objectives.append(name + ": " + "; ".join(sources))
            frequency_sources = [
                owners[v]
                for v in params.values()
                if isinstance(v, str)
                and v in owners
                and modules[owners[v]]["class"].endswith("DatasetWeights")
            ]
            if len(set(frequency_sources)) > 1:
                add(
                    "warning",
                    "MULTIPLE_COMPENSATION",
                    name,
                    "Несколько частотных источников: проверьте, что один дисбаланс не компенсируется повторно.",
                )
    _metadata(report, metadata if metadata is not None else config.get("metadata"), resolved)
    if batch is None:
        add(
            "pending",
            "RUNTIME",
            "batch",
            "Shapes, dtype, masks и scalar losses проверяются на первом вызове; можно передать batch=engine.context.data.",
        )
    else:
        _batch(report, batch, modules, resolved)
    return report


def _recipe_checks(report, modules, params, signals):
    optimizer = params.get("optimizer", {})
    accumulation = optimizer.get("accumulation", 1)
    if isinstance(accumulation, int) and accumulation > 1:
        if "optimizer_d" in modules and optimizer.get("accumulation_mode", "exact") == "exact":
            report.add(
                "error",
                "GAN_ACCUMULATION",
                "modules.optimizer.params",
                "Дискриминатор меняется между графами генератора. Для этого GAN выберите accumulation=1.",
            )
        if modules.get("loss", {}).get("class", "").endswith(".ContrastiveLoss"):
            report.add(
                "warning",
                "LOCAL_NEGATIVES",
                "modules.loss",
                "В InfoNCE отрицательные примеры выбираются внутри каждого микробатча.",
            )
    # Проверяем только стандартную связку. В своих сценариях фазы могут завершать модули.
    if modules.get("phase", {}).get("class") == "starling_ml.modules.control.phase.PhaseManager":
        phase = params["phase"]
        enabled = (
            phase.get("validate_at_start")
            or phase.get("validate_at_end", True)
            or phase.get("validate_every")
        )
        if (
            enabled
            and "step_completed" in signals
            and not signals.intersection({"phase_completed", "validation_completed"})
        ):
            severity = (
                "error" if {"run", "optimizer", "batch", "model"} <= modules.keys() else "warning"
            )
            report.add(
                severity,
                "VALIDATION_BLOCK",
                "modules.phase.params",
                "Включена валидация, но нет блока с phase_completed.",
            )


def _settings(report, name, kind, p):
    add = report.add
    if kind == "Synchronize":
        from .distributed import Synchronize

        try:
            Synchronize.validate(**p)
        except ValueError as exc:
            add("error", "SYNCHRONIZE", f"modules.{name}.params", str(exc))
    overlap = kind in {
        "DiceLoss",
        "IoULoss",
        "TverskyLoss",
        "OverlapLoss",
        "GeneralizedDiceLoss",
        "ForegroundDiceLoss",
    }
    binary = kind in {"BCEWithLogits", "BinaryFocalWithLogits", "FocalLoss"}
    categorical = kind in {"CrossEntropy", "MulticlassFocalLoss"}
    if overlap or binary or categorical or kind in {"MSELoss", "L1Loss"}:
        reduction = p.get("reduction", "element_mean" if categorical else "pair_mean")
        options = (
            {"element_mean", "sample_mean"}
            if categorical
            else {"pair_mean", "sample_mean", "class_macro"}
            if overlap
            else {"pair_mean", "sample_mean", "class_macro", "element_mean"}
        )
        if reduction not in options:
            add("error", "REDUCTION", name, f"Недопустимая reduction {reduction}.")
        norm = p.get("element_normalization", "weight_sum")
        if norm not in {"weight_sum", "valid_count"}:
            add(
                "error", "NORMALIZATION", name, "element_normalization: weight_sum или valid_count."
            )
        denominator = "сумма importance" if norm == "weight_sum" else "число валидных элементов"
        report.objectives.append(
            f"{name}: {kind}; reducer={reduction}; "
            + (
                "TP/FP/FN внутри ratio, внешние веса нормируются."
                if overlap
                else f"element denominator={denominator}; costs только в числителе."
            )
        )
        if p.get("element_weight") is not None and norm == "weight_sum":
            add(
                "warning",
                "WEIGHT_CANCELLATION",
                name,
                "Постоянный element importance сокращается при нормировке; это не абсолютная цена ошибки.",
            )
        if overlap and p.get("element_weight") is not None:
            add(
                "warning",
                "OVERLAP_CANCELLATION",
                name,
                "Постоянный множитель TP/FP/FN сокращается при smooth=0; используйте target-class map для различий между пикселями.",
            )
        if (
            overlap
            and p.get("empty_target", "ignore") == "ignore"
            and (
                p.get("case_class_weight") is not None
                or p.get("empty_weight") is not None
                or p.get("empty_cost", 1) != 1
            )
        ):
            add(
                "warning",
                "EMPTY_IGNORED",
                name,
                "Пустые masks исключены: empty case weight/cost не действует.",
            )
        if overlap and (p.get("present_weight") is not None or p.get("empty_weight") is not None):
            add(
                "warning",
                "PRESENCE_NORMALIZATION",
                name,
                "present/empty нормируются в reducer; в однородной группе общий factor сокращается.",
            )
        if overlap and p.get("aggregation", "sample") not in {"sample", "batch", "batch_stats"}:
            add("error", "AGGREGATION", name, "Неизвестный способ объединения overlap stats.")
        if overlap and p.get("mode", "multilabel") not in {"binary", "multilabel", "multiclass"}:
            add("error", "TASK_MODE", name, "Неизвестный task mode.")
        if overlap and p.get("empty_target", "ignore") not in {
            "ignore",
            "standard",
            "penalize",
            "false_positive",
        }:
            add("error", "EMPTY_POLICY", name, "Неизвестная empty policy.")
        if overlap and p.get("aggregation", "sample") in {"batch", "batch_stats"}:
            add(
                "warning",
                "BATCH_STATS",
                name,
                "Сначала суммируются TP/FP/FN; это не среднее sample Dice. Sample/case weights входят внутрь stats.",
            )
        for key in (
            "positive_cost",
            "negative_cost",
            "label_cost",
            "empty_cost",
            "class_weight",
            "sample_weight",
        ):
            value = p.get(key)
            if isinstance(value, (int, float)) and (
                value < 0 or not __import__("math").isfinite(value)
            ):
                add("error", "WEIGHT_VALUE", name, f"{key} должен быть конечным и неотрицательным.")
    if kind == "Checkpoint" and p.get("full_state", True):
        from .modules.monitoring.checkpoint import EARLY_SIGNALS

        if p.get("signal") in EARLY_SIGNALS:
            add(
                "error",
                "EARLY_CHECKPOINT",
                f"modules.{name}.params.signal",
                "Для полного снимка выберите step_finalized или run_end.",
            )
    # Проверяем числа до тяжёлого setup. Ссылки на Context разрешатся в самом модуле.
    limits = {
        "RunManager": ("max_steps", "validate_every"),
        "PhaseManager": ("validate_every",),
        "BatchSource": ("batch_size",),
        "OptimizationManager": ("accumulation",),
    }
    for key in limits.get(kind, ()):
        if key not in p or (key == "validate_every" and p[key] is None):
            continue
        if isinstance(p[key], str) and p[key].startswith("$ctx:"):
            continue
        try:
            count(p[key], minimum=1 if key in {"batch_size", "accumulation"} else 0)
        except ValueError as error:
            add("error", key.upper(), f"modules.{name}.params.{key}", str(error))
            return
    if kind == "OptimizationManager":
        if isinstance(p.get("accumulation"), int) and p["accumulation"] > 1:
            code = (
                "MICRO_MEAN"
                if p.get("accumulation_mode", "exact") == "micro_mean"
                else "EXACT_MEMORY"
            )
            text = (
                "Среднее microbatch losses отличается при разных denominators."
                if code == "MICRO_MEAN"
                else "Exact сохраняет графы microbatches до backward; память растёт с accumulation."
            )
            add("warning", code, name, text)
    if kind == "DatasetWeights":
        if p.get("gamma", 0.5) > 1:
            add(
                "warning",
                "STRONG_COMPENSATION",
                name,
                "gamma > 1 усиливает дисбаланс сильнее inverse frequency.",
            )
        if p.get("missing", "error") != "error":
            add(
                "warning",
                "MISSING_CLASS",
                name,
                "Политика missing не создаёт положительные обучающие данные для отсутствующего класса.",
            )
    if kind == "PresenceWeights":
        add(
            "warning",
            "PRESENCE_NORMALIZATION",
            name,
            "present/empty — относительные weights; общий коэффициент однородного batch сокращается. Для абсолютного штрафа используйте empty_cost.",
        )
    if kind == "FrequencyWeights":
        add(
            "warning",
            "LEGACY_FREQUENCY",
            name,
            "Legacy epsilon скрывает zero counts; рекомендуется DatasetWeights с missing policy.",
        )
    if kind == "LossMixer" and p.get("mode", "sum") == "normalized_sum":
        add(
            "warning",
            "TERM_NORMALIZATION",
            name,
            "Общее масштабирование всех term weights сокращается.",
        )


def _metadata(report, metadata, params):
    if not metadata:
        report.add(
            "pending",
            "METADATA",
            "metadata",
            "Нужны task_mode, class_names и dataset counts для проверки источников весов и фона.",
        )
        return
    if not isinstance(metadata, Mapping):
        report.add("error", "METADATA", "metadata", "Ожидается словарь metadata.")
        return
    add = report.add
    names = metadata.get("class_names", [])
    if names and len(set(names)) != len(names):
        add("error", "CLASS_MAPPING", "metadata", "Имена классов должны быть уникальны.")
    background = metadata.get("background_class_id")
    if background is not None and (
        not isinstance(background, int) or not 0 <= background < len(names)
    ):
        add("error", "BACKGROUND", "metadata", "background_class_id вне class mapping.")
    if (
        metadata.get("task_mode") == "multiclass"
        and background is None
        and metadata.get("contains_background")
    ):
        add(
            "warning",
            "NO_BACKGROUND",
            "metadata",
            "Softmax не предсказывает «ни один класс»: явно задайте ROI/ignore или background channel.",
        )
    if metadata.get("split", "train") != "train":
        add(
            "warning",
            "STATISTICS_SPLIT",
            "metadata",
            "Частотные веса обычно считают только по train split.",
        )
    if metadata.get("sampling_changed"):
        add(
            "warning",
            "SAMPLING_DISTRIBUTION",
            "metadata",
            "Oversampling/cropping меняет распределение; исходные inverse frequencies могут повторно компенсировать дисбаланс.",
        )
    import torch

    for key, value in metadata.items():
        if key.endswith("_count") and isinstance(value, (list, tuple, torch.Tensor)):
            tensor = torch.as_tensor(value)
            if not torch.isfinite(tensor).all() or (tensor < 0).any():
                add("error", "COUNTS", key, "Counts должны быть конечными и неотрицательными.")
            if names and tensor.numel() != len(names):
                add("error", "COUNT_SHAPE", key, "Количество counts не совпадает с class mapping.")
    for name, p in params.items():
        if "include_classes" in p and p["include_classes"] is not None and names:
            if any(not isinstance(c, int) or not 0 <= c < len(names) for c in p["include_classes"]):
                add("error", "INCLUDE_CLASSES", name, "include_classes вне class mapping.")


def _batch(report, batch, modules, params):
    import torch

    if not isinstance(batch, Mapping):
        report.add("error", "BATCH", "batch", "Ожидается mapping context keys → values.")
        return
    for name, p in params.items():
        if ".losses." not in modules[name]["class"]:
            continue
        output = p.get("output")
        if output in batch:
            value = batch[output]
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                report.add(
                    "error", "SCALAR_LOSS", name, "Objective должен возвращать scalar tensor."
                )
            elif not torch.isfinite(value).all():
                report.add("error", "FINITE_LOSS", name, "Loss не является конечным.")
        else:
            report.add(
                "pending",
                "LOSS_OUTPUT",
                name,
                "Loss ещё не вычислен; его shape/finite проверит первый вызов.",
            )
        pred, target = batch.get(p.get("prediction")), batch.get(p.get("target"))
        if isinstance(pred, torch.Tensor) and isinstance(target, torch.Tensor):
            if pred.device != target.device:
                report.add(
                    "error", "DEVICE", name, "Prediction и target находятся на разных устройствах."
                )
            if not pred.is_floating_point():
                report.add("error", "DTYPE", name, "Prediction должен иметь floating dtype.")


def _runtime_references(report, name, kind, params, contract, owners):
    """Строковые runtime keys проверяются отдельно от setup-ссылок $ctx."""
    roles = set()
    if kind in {
        "BCEWithLogits",
        "BinaryFocalWithLogits",
        "FocalLoss",
        "CrossEntropy",
        "MulticlassFocalLoss",
        "MSELoss",
        "L1Loss",
        "DiceLoss",
        "IoULoss",
        "TverskyLoss",
        "OverlapLoss",
        "GeneralizedDiceLoss",
        "ForegroundDiceLoss",
    }:
        roles = {
            "prediction",
            "target",
            "positive_cost",
            "negative_cost",
            "label_cost",
            "label_weight",
            "element_weight",
            "case_class_weight",
            "class_weight",
            "sample_weight",
            "positive_weight",
            "negative_weight",
            "present_weight",
            "empty_weight",
            "empty_cost",
            "valid_mask",
        }
    elif kind in {"Forward", "MoveToDevice", "Select", "Detach", "TensorTransform", "AddNoise",
                  "Synchronize"}:
        roles = {"input"}
    elif kind in {"OptimizationManager", "ObjectiveMetric"}:
        roles = {"loss", "normalizer"}
    elif kind == "DecodeQueries":
        roles = {"prediction"}
    elif kind == "PresenceWeights":
        roles = {"target", "present_weight", "empty_weight", "valid_mask"}
    elif kind == "TargetClassWeights":
        roles = {"target", "weights"}
    readable = readable_keys(contract)
    keys = [
        params[k] for k in roles if isinstance(params.get(k), str) and not params[k].startswith("$")
    ]
    if kind == "Forward":
        if params.get("input") is not None and params.get("inputs") is not None:
            report.add("error", "FORWARD_INPUTS", name, "Укажите только input или inputs.")
        inputs = params.get("inputs", [])
        keys += list(inputs.values()) if isinstance(inputs, Mapping) else list(inputs or [])
    if kind == "WeightProduct":
        keys += list(params.get("inputs", []))
    if kind == "LossMixer":
        for term in params.get("terms", []):
            if not isinstance(term, Mapping) or "loss" not in term:
                report.add("error", "MIXER_TERM", name, "Каждый term должен содержать loss key.")
                continue
            keys.append(term["loss"])
            if "weight_key" in term:
                keys.append(term["weight_key"])
    for key in keys:
        if key not in owners or key not in readable:
            report.add(
                "error", "RUNTIME_KEY", name, f"{key}: нет владельца или права чтения в контракте."
            )
    writable = set(contract.get("creates", ())) | set(contract.get("updates", ()))
    outputs = params.get("outputs")
    if kind in {"BatchSource", "DataLoaderSource", "Forward", "HFForward"} and outputs is not None:
        if not outputs or not isinstance(outputs, (Mapping, list, tuple)):
            report.add("error", "OUTPUTS", name, "Ожидается непустое отображение выходов.")
            return
        if not isinstance(outputs, Mapping) and kind != "DataLoaderSource":
            report.add("error", "OUTPUTS", name, "Ожидается словарь выходов.")
            return
        if len(set(outputs)) != len(outputs):
            report.add("error", "OUTPUTS", name, "Выходы должны быть уникальны.")
        for key in outputs:
            if key not in writable:
                report.add(
                    "error",
                    "OUTPUT_KEY",
                    f"modules.{name}.params.outputs.{key}",
                    f"Нет права записать {key}.",
                )
        if kind == "Forward":
            return
    output_key = "step_loss" if kind == "OptimizationManager" else "output"
    output = params.get(output_key)
    if kind == "MoveToDevice" and output is None:
        output = params["input"]
    if kind == "DatasetWeights" and params["balance"] == "binary":
        for key in ("positive_output", "negative_output"):
            if params[key] not in writable:
                report.add("error", "OUTPUT_KEY", name, f"Нет права записать {params[key]}.")
        return
    if isinstance(output, str) and output not in writable:
        report.add(
            "error",
            "OUTPUT_KEY",
            f"modules.{name}.params.{output_key}",
            f"Нет права записать {output}.",
        )
