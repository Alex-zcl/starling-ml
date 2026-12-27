# Starling ML 0.7.0

[![CI](https://github.com/Alex-zcl/starling-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Alex-zcl/starling-ml/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/starling-ml.svg)](https://pypi.org/project/starling-ml/)
[![Python](https://img.shields.io/pypi/pyversions/starling-ml.svg)](https://pypi.org/project/starling-ml/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Alex-zcl/starling-ml/blob/main/LICENSE)

Небольшой конфигурируемый движок для PyTorch. Пользователь импортирует Engine,
получает обычный словарь стандартного конфига, меняет параметры и запускает его.
Математика, загрузка данных, оптимизация и мониторинг остаются отдельными модулями.

## Быстрый запуск

Версия 0.7.0 в этой ветке требует Python 3.10+. Установите её из корня репозитория.

```bash
python -m pip install -e .
```

```python
from starling_ml import Engine, get_config

config = get_config("weighted_segmentation", max_steps=5)
config["modules"]["optimizer"]["params"]["lr"] = 3e-4

engine = Engine(config)
print(engine.analysis)
engine.run()
print(engine.context.data["optim.main.loss"])
```

Для полноценного запуска с готовым профилем наблюдения:

```python
from starling_ml import Engine, get_experiment_config

config = get_experiment_config(
    "segmentation_validation",
    max_steps=5,
    monitoring="standard",  # console + tqdm + runs/.../experiment.log
    monitoring_options={"run_name": "first-segmentation"},
)
Engine(config).run()
```

Профилю `standard` нужен пакет tqdm. Установите его через `python -m pip install -e ".[progress]"`. Профиль `tracking` дополнительно
пишет TensorBoard. ClearML включается только явно профилем `clearml`.

Стандартные конфиги используют маленькие синтетические datasets и модели.
Они проверяют исполнимость сценария, но не заменяют подготовку реального dataset.
Никакие модели не скачиваются. Для работы с detection-рецептами установите
`python -m pip install -e '.[detection]'`.

CLI использует тот же API:

```bash
starling-ml --recipe weighted_segmentation --analyze-only
starling-ml --recipe segmentation_validation --steps 3
starling-ml --config configs/standard/classification.yaml --steps 2
```

Python-модуль называется `starling_ml`: имя `starling` уже занято другим
проектом в PyPI, поэтому Starling ML не захватывает чужое пространство импортов.

## Один конфиг для CPU и нескольких GPU

Для одного процесса достаточно `launch(cfg)`. По умолчанию `get_config` выбирает
CPU. Список `devices` указывает индексы видимых GPU и меняет устройство модели
и батчей в копии конфига. Исходный словарь остаётся доступен для следующего опыта.

```python
from starling_ml import get_config, launch

if __name__ == "__main__":
    cfg = get_config("classification", max_steps=2)
    launch(cfg, devices=[0, 1])
```

| Как запустить | Что произойдёт |
|---|---|
| `launch(cfg, devices=[0])` | Обучение в текущем процессе на GPU 0 |
| `launch(cfg, devices=[1, 3])` | Два дочерних процесса, по полной копии модели на GPU 1 и 3 |
| `torchrun --standalone --nproc-per-node=2 examples/train_distributed.py` | `launch(cfg)` использует готовые процессы и выбирает GPU по `LOCAL_RANK` или CPU при отсутствии CUDA |

Вызов в текущем процессе возвращает завершившийся `Engine`. При создании
дочерних процессов родитель получает `None` после их завершения. Внутри
`torchrun` длина явного списка должна совпадать с числом процессов.
Вызовы `Engine(cfg).run()`, `distributed_session`, `distributed_config` и
`run_experiments` по-прежнему доступны. Подробности и пример для собственного
счётчика есть в [руководстве по переходу](MIGRATION.md).

## Конфигурация

Четыре основные секции: `constants`, `modules`, `contracts`, `pipeline`.
Необязательная `metadata` описывает задачу, class mapping, background и statistics.
`Engine(config)` принимает dict, путь к единому YAML или каталог старых четырёх YAML.
`get_config()` каждый раз возвращает независимый словарь.

```python
from starling_ml import get_config, save_config, Engine
config = get_config("classification")
save_config(config, "experiment.yaml")
Engine("experiment.yaml").run()
```

Ссылки `$const:name` и `$ctx:key` разрешаются в setup. Runtime-параметры вроде
`prediction="model.output"` обозначают context keys и читаются при вызове модуля.
Контракт объявляет `creates`, `reads`, `updates` и `mutates`. Setup сортируется по
зависимостям `$ctx`; runtime pipeline выполняется в записанном пользователем порядке.
Конфиги с пользовательскими import paths должны быть доверенными Python-конфигами.

## Частичные конфиги и фазы

Готовый recipe и независимые возможности можно собирать без вариантов файлов
«с логами/без логов». `compose` запрещает молчаливую перезапись одинаковых модулей:

```python
from starling_ml import Engine, compose, recipe, monitoring_profile

config = compose(
    recipe("segmentation_validation", max_steps=5),
    monitoring_profile(
        "standard",
        run_name="experiment-01",
        phase_scalars={
            "train": {"loss": "optim.main.loss", "dice": "metrics.train.dice_mean"},
            "validation": {"loss": "metrics.validation.loss", "dice": "metrics.validation.dice_mean"},
        },
    ),
)
Engine(config).run()
```

`RunManager` отвечает только за глобальный lifecycle и успешные optimizer steps.
`PhaseManager` владеет текущей фазой, переходами и счётчиками `phase.*`. Engine не
содержит специальных веток для train/validation. Для stateful loss/metrics используйте
отдельные экземпляры; `phase_module()` разворачивает шаблон с `{phase}` в независимые
train/validation-модули. Низкоуровневые явные modules/contracts/pipeline сохранены.

Профили monitoring: `none`, `console`, `progress`, `text`, `tensorboard`, `clearml`,
`standard` и `tracking`. Общий `RunDirectoryManager` публикует пути к log,
TensorBoard, checkpoints и artifacts; логгеры только читают Context.

## Стандартные сценарии

| Имя get_config | Исполняемый пример |
|---|---|
| classification | MLP + multiclass CE |
| regression | MLP + MSE |
| segmentation | 2D softmax CE + Dice |
| segmentation3d | 3D softmax CE + Dice |
| multilabel | sigmoid BCE + Dice |
| weighted_segmentation | dataset pixel costs для focal, study weights и ручные class priorities для Dice |
| segmentation_validation | полный train/validation lifecycle с накоплением confusion stats |
| language_model | causal GRU, token logits `[B,T,C]`, CE с class_dim=-1 |
| diffusion | DDPM forward noise process + noise predictor |
| contrastive | две views, symmetric InfoNCE |
| distillation | student/teacher KL с temperature |
| rl_bandit | categorical policy gradient для contextual bandit |
| gan | discriminator/generator, два optimizer, detach и freeze |
| detection | query model, Hungarian matching, boxes; требует scipy |
| instance_segmentation | detection baseline с matched masks; требует scipy |

Для последних двух: `python -m pip install '.[detection]'`.
Внешние SMP, MONAI, Transformers, Diffusers, nnU-Net и логгеры подключаются лениво.
Матрица реальных возможностей и границ — в `INTEGRATIONS.md`.

## Подключение своих данных и моделей

В стандартном конфиге замените factory и kwargs модуля `dataset` на import path
вашего map-style dataset. Для рецепта с валидацией замените также `validation_dataset`. Каждая запись должна иметь `input` и `target` (или измените
`batch.params.outputs`). `BatchSource` поддерживает batch size, shuffle, seed,
cycle, drop_last и пользовательский `collate_fn` callable/import path.
Для ragged targets используйте явный collate: padding никогда не добавляется скрыто.
Затем замените `model.params.factory` и `model.params.kwargs` на свой torch.nn.Module.

`PrepareModel` переносит модель на устройство до создания optimizer; модули
`MoveToDevice` переносят вложенные batches, сохраняя целочисленные labels.
При замене outputs обновляйте также contracts и параметры consumers.

## Проверка конфигурации

`analyze_config()` возвращает ошибки, предупреждения, непроверенные условия и
сводку objectives. `Engine` автоматически блокирует структурные ошибки; предупреждения
пользователь печатает через report. После setup доступны dataset metadata:

```python
from starling_ml import Engine, analyze_config, get_config

config = get_config("weighted_segmentation", max_steps=2)
with Engine(config) as engine:
    engine.setup()
    report = analyze_config(config, metadata=engine.context.data.get("data.statistics"))
    print(report)
    report.raise_for_errors()
    engine.run()
```

`batch=engine.context.data` дополнительно проверяет опубликованные runtime outputs.
Анализатор не потребляет batch, не делает optimizer step и не меняет формулу.
Полное описание предупреждений — в `CONFIG_ANALYZER.md`.

## Сохранение и продолжение

Для запуска без записи достаточно `launch(get_config("classification"))`.
Следующий пример хранит два последних снимка и независимо от них две лучшие сети.

```python
from starling_ml import compose, get_config, launch, module_fragment

cfg = compose(
    get_config("segmentation_validation", max_steps=100),
    module_fragment(
        "recovery", "starling_ml.modules.monitoring.checkpoint.CheckpointManager",
        dict(directory="runs/pets/checkpoints", every_steps=20, every_minutes=30,
             keep=2, save_on_exit=True),
        {"reads": ["run.step"]},
    ),
    module_fragment(
        "save_dice", "starling_ml.modules.saving.model.ModelSaver",
        dict(model="$ctx:model.instance", monitor="metrics.validation.dice_mean",
             mode="max", keep=2, directory="runs/pets/weights/dice"),
        {"reads": ["model.instance", "run.step", "metrics.validation.dice_mean"]},
    ),
)

if __name__ == "__main__":
    launch(cfg)
```

После прерывания замените вызов на **одну** из следующих строк. Используйте
то же число процессов. Для двух GPU добавьте `devices=[0, 1]` в оба запуска.

```python
launch(cfg, resume="runs/pets/last")
launch(cfg, resume="runs/pets/checkpoints/step_40")
launch(resume="runs/pets/last")  # Берёт config.yaml из проверенного каталога.
```

Если последний снимок записан после шага 40, работа начнётся с шага 41.
Для произвольного каталога передайте путь к его `last.json`. Автоматический
поиск предупреждает о повреждении и выбирает предыдущую исправную точку.
Для явно указанного каталога ошибка останавливает запуск. Несовместимость
конфигурации всегда требует решения пользователя.

Один `CheckpointManager` реагирует на любое из заданных условий. Для ручного
запроса отправьте `self.signal("checkpoint_requested")` из модуля. При
`RunDirectoryManager` можно задать `directory="$ctx:run.checkpoint_directory"`
и добавить ключ в `reads`. Таймер измеряет время с момента запуска или
последнего сохранения и начинается заново после восстановления.

Для экспорта генератора GAN создайте ещё один `ModelSaver` с
`model="$ctx:model.instance"`, отдельным каталогом и `signal="run_end"`.
Для дискриминатора укажите `$ctx:discriminator.instance` и соответствующий
ключ в `reads`. Вместо метрики можно задать `every_steps=50`. При отборе
по свежей метрике `metrics_ready` учитываются префикс и фаза. По умолчанию
фаза берётся из конца префикса, для нестандартного имени укажите `phase`.
NaN и бесконечности пропускаются. На границе top-k при равенстве остаётся
ранний результат. Файлы содержат обычный state_dict без префикса DDP.

### Новый эксперимент из весов

```python
from pathlib import Path

fresh = get_config("segmentation_validation", max_steps=10)
weights = next(Path("runs/pets/weights/dice").glob("*.pt"))
fresh["modules"]["model"]["params"]["pretrained"] = str(weights)
launch(fresh)
```

Пример берёт один из сохранённых файлов. Для определённой модели укажите
путь из события `model_saved`. Счётчики и оптимизатор создаются заново.

### Прямой Engine

```python
from starling_ml import Engine, get_config
from starling_ml.checkpoint import save_checkpoint, load_checkpoint

config = get_config("classification", max_steps=2)
engine = Engine(config).run()
path = save_checkpoint(engine, "runs/demo/checkpoints/step_2")
continued = load_checkpoint(Engine(config), path).run()
```

Старые имена с расширением, например `checkpoint.pt`, сохраняют формат v1.
Подробнее о проверке плана, границах точности и переходе с 0.6 см.
[миграцию](MIGRATION.md) и [устройство снимка](RESUME_NOTES.md).
Полные снимки и конфиги с импортами загружайте только из доверенных источников.

## Накопление и параллельность

Exact accumulation объединяет достаточные stats objective и сохраняет графы всех
microbatches до backward. Это требует больше памяти. Старое усреднение microbatch losses
доступно как `accumulation_mode="micro_mean"`. Для внешнего scalar в exact режиме
нужен явный normalizer или собственный Objective. Подробности — в `LOSS_WEIGHTING.md`.

В DDP размер батча локальный. Для полных одинаковых микробатчей глобальный
размер равен `batch_size × world_size × accumulation`. В обучении `BatchSource`
строит общую перестановку по seed, отбрасывает хвост короче числа процессов и
раздаёт индексы с шагом `world_size`. При `drop_last=True`
также отбрасывается неполный локальный батч. Валидация сохраняет все индексы
ровно по одному разу, включая последний неполный батч. Для уже разделённого
датасета задайте `distributed=False`. При этом стандартная валидация допускает
пустой локальный набор, если данные есть хотя бы у одного процесса. У внешнего
`DataLoaderSource` за разбиение и отсутствие повторов отвечает его sampler.
Общий seed задаёт инициализацию и порядок данных. После создания сетей процессы
получают отдельные потоки случайных чисел для шумов, аугментаций и Dropout.

[Двухпроцессный тест Gloo](examples/check_ddp.py) сравнивает loss и градиенты с единым батчем. [Пример DDP](examples/train_distributed.py) запускается через torchrun. Обе проверки прошли на CPU в GitHub Actions. Для запуска независимых экспериментов с разными конфигами есть [отдельный пример](examples/check_launcher.py).

## Документы для передачи следующему разработчику

Начать с `HANDOFF.md`, затем `PHILOSOPHY.md`, `LOSS_WEIGHTING.md`, `CONFIG_ANALYZER.md`.
[План разработки](ROADMAP.md) и [известные ограничения](KNOWN_ISSUES.md) описывают дальнейшие задачи. `VALIDATION_REPORT.md` отделяет выполненные
проверки от ограничений. `RESUME_NOTES.md` фиксирует состояние и следующие работы.
`AUDIT_v0.2.0.md` и `WEIGHTING_DESIGN.md` — исторические материалы, не описание API.

## Разработка и безопасность

Инструкции для изменений находятся в `CONTRIBUTING.md`, история релизов — в
`CHANGELOG.md`. Проект распространяется по лицензии MIT. Конфиги содержат Python
import paths, а checkpoints используют PyTorch serialization: загружайте их только
из доверенных источников. Уязвимости следует сообщать через GitHub private
vulnerability reporting, как описано в `SECURITY.md`.
