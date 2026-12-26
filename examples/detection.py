"""Как преобразовать выходы QueryDetector в объекты для AP при IoU 0.5."""

from starling_ml import Engine, get_config
from starling_ml.ops.detection import detection_ap

cfg = get_config("instance_segmentation", max_steps=2)
cfg["modules"]["decode"] = {
    "class": "starling_ml.modules.detection.DecodeQueries",
    "params": {"threshold": 0.3, "mask_threshold": 0.5},
}
cfg["contracts"]["decode"] = {"reads": ["model.output"], "creates": ["detection.objects"]}
body = cfg["pipeline"][-1]["while"]["body"]
body.insert(body.index({"call": "loss"}), {"call": "decode"})
ctx = Engine(cfg).run().context.data
# Показываем формат AP на последнем учебном батче. Для оценки нужна отдельная выборка.
for masks in (False, True):
    result = detection_ap(
        ctx["detection.objects"], ctx["batch.target"], num_classes=2, use_masks=masks
    )
    print("masks" if masks else "boxes", result)
