# Переход на Starling ML 0.7.0

Обычные вызовы `Engine(cfg).run()` и `launch(cfg, devices)` сохраняются.
Для нового эксперимента [подключите менеджер и экспорт весов](README.md#сохранение-и-продолжение)
по отдельности. Каталог должен быть доступен всем процессам одной машины.

| Сценарий | Вызов |
|---|---|
| Снимок 0.6 на CPU | `launch(cfg, resume="old.pt")` |
| Снимки 0.6 на двух GPU | `launch(cfg, [0, 1], resume="old-{rank}.pt")` |
| Продолжить v2 без внешнего YAML | `launch(resume="runs/pets/last")` |
| Проверить определённый шаг | `launch(cfg, resume="runs/pets/checkpoints/step_40")` |
| Начать заново с весами | `cfg["modules"]["model"]["params"]["pretrained"] = "weights.pt"`, затем `launch(cfg)` |

Прежние `Checkpoint` и `LoadCheckpoint` работают с файлами v1. Не совмещайте
загрузчик с аргументом `resume`. Для v1 сохраните исходный конфиг и состав
модулей. Без сохранённого YAML проверить все параметры эксперимента невозможно.
То же ограничение действует для несериализуемой конфигурации v2. Не включайте
секреты в конфиг. Для параметров с именами вроде `api_key` запись YAML отключается.

### Как прочитать диагностику

Если изменить LR с 0.001 на 0.01 при продолжении, запуск завершится до
применения состояния оптимизатора.

```text
modules.optimizer.params.lr: сохранено 0.001, задано 0.01. Верните исходное значение или начните новый запуск с pretrained
```

Сравниваются разрешённые ссылки на константы, параметры вычислительных модулей,
их порядок, контракты и pipeline. Разрешены изменения пассивных журналов, путей
записи и периодов. Контракты новых журналов проходят обычный анализ. Для
изменения архитектуры, данных, batch size, числа процессов или математики
потерь начните новый эксперимент. Продление `max_steps` допустимо при неизменном
расписании зависимых модулей. Например, изменение `T_max` у CosineAnnealingLR
отклоняется. Уже выполненная финальная валидация остаётся частью истории.

У `ObjectFactory` параметр `pretrained` задаётся рядом с `factory`.
Внутри `kwargs` сохраняется API внешней фабрики. У HFAutoModel параметр
`pretrained` по-прежнему обозначает источник Hugging Face. Для отдельного
экспорта у HFAutoModel и MonaiNetwork используйте `weights_path`. При полном
восстановлении повторное чтение экспорта Starling не требуется.

---

# Переход на Starling ML 0.6.0

Вместо ручной подготовки стандартного рецепта в каждом процессе можно вызвать
`launch`. Сохраните этот код в `train.py` и запустите `python train.py` на CPU
либо `torchrun --standalone --nproc-per-node=2 train.py` на одной машине.

```python
from starling_ml import get_config, launch

if __name__ == "__main__":
    cfg = get_config("classification", max_steps=2)
    launch(cfg)
```

При прямом запуске укажите `launch(cfg, devices=[0])` для одной GPU или
`launch(cfg, devices=[0, 1])` для двух. Передавайте обычный словарь до
`distributed_config`. Для уже инициализированной группы сохраняется её владелец.
Список GPU относится к видимым устройствам после применения `CUDA_VISIBLE_DEVICES`.
Фиксированный `device="cuda:0"` несовместим с несколькими GPU.

## Что проверить при переходе с 0.5.0

- Подклассы `OptimizationManager`, `Adam`, `PrepareModel` и `BatchSource` сохраняют поддержку DDP. Для собственного оптимизатора объявите атрибут класса `ddp_model_arg = "network"`, если аргумент `network` в `setup` получает ссылку вида `"$ctx:model.instance"` на выход `PrepareModel`. Для стандартных модулей `optimizer` и `optimizer_d` отсутствие такой связи вызывает ошибку до обучения.
- Размер батча указывается на процесс. Для сохранения глобального батча 16 при двух GPU и двух микробатчах задайте `batch_size=4` и `accumulation=2`.
- Для инициализации сетей и общей перестановки данных сохраняется исходный `seed`. После создания моделей в DDP каждый процесс получает `(seed + 1 + rank) % 2**32` для PyTorch, Python и NumPy. При продолжении обучения используются сохранённые состояния генераторов каждого процесса.
- Стандартная валидация распределяет индексы с шагом по числу процессов. Не вызывайте коллективные операции внутри её цикла. Завершайте накопление в `validation_end`, включая процесс без локальных данных.
- Для внешнего источника оставьте собственное разбиение. Встроенному `BatchSource` с уже разбитыми данными задайте `distributed=False`. Для обучения нужны одинаковые числа шагов. Для валидации исключите дополнение повторными образцами и `drop_last`.
- При `distributed=False` у стандартного `validation_batch` адаптер DDP включает `pre_sharded=True`. Для вручную созданного `BatchSource` эту опцию можно передать явно вместе с `cycle=False`. Проверка наличия данных проходит один раз в `setup` на всех процессах. Пустая локальная часть разрешена, полностью пустая выборка отклоняется.
- В режиме `exact` внешнему скаляру нужен знаменатель даже при одном микробатче. Запишите его в контекст, добавьте ключ в `reads` оптимизатора и передайте имя в `normalizer`. Для смеси с разными знаменателями используйте собственные `Objective`. Пример с числом размеченных токенов есть в [Florence-2](examples/check_integrations.py).
- У `SegmentationMetrics` прежний `iou` считается по общим TP, FP и FN. Чтобы дополнительно получить вектор средних IoU по изображениям, задайте `image_iou="metrics.validation.image_iou"` и добавьте этот ключ в `creates`. Пары с пустым объединением пропускаются. Если подходящих изображений нет, результат для класса равен нулю.
- В `detection_ap` все предсказания класса с одинаковым score входят в один порог точности и полноты. Это устраняет зависимость AP от порядка сбора изображений. При совпадении score результат может отличаться от 0.5.0 даже на одном процессе.
- Общие журналы пишет процесс 0. Пути полных снимков должны содержать `{rank}`. При восстановлении сохраняйте число процессов, разбиение и набор модулей.
- Для стандартного снимка DDP 0.5.0 библиотека преобразует полный курсор `validation_batch` в локальный до первого либо после последнего батча. Нужен прежний набор без перемешивания и обрезки. В середине валидации миграция запрещена. Требования к длине, rank, размеру группы и параметрам обучающей выборки сохраняются.

## Собственный счётчик

Если модуль публикует тензор `local_errors`, создайте отдельный выход и вызовите
модуль после обхода, до чтения `total_errors` потребителем.

```python
cfg["modules"]["sync_errors"] = {
    "class": "starling_ml.distributed.Synchronize",
    "params": {"input": "local_errors", "output": "total_errors", "operation": "sum"},
}
cfg["contracts"]["sync_errors"] = {"reads": ["local_errors"], "creates": ["total_errors"]}
# Вставьте {"call": "sync_errors"} в общий участок pipeline.
```

Входы `[2, 0, 5]` и `[1, 4, 3]` дадут на обоих процессах `[3, 4, 8]` и при повторном
вызове. Внутри своего модуля можно импортировать функции из `starling_ml.distributed`.
Все участники вызывают их в одинаковом порядке с плотными тензорами одинаковой
формы и dtype на локальном устройстве группы. Gloo проверен на CPU, для NCCL
используйте текущую GPU. Без группы действует тот же интерфейс для одного участника.

| Операция конфига | Функция | Результат на каждом процессе |
|---|---|---|
| `sum`, `mean` | `global_sum`, `global_mean` | Поэлементная сумма или среднее с autograd. Для целых среднее вещественное |
| `min`, `max` | `global_min`, `global_max` | Поэлементный минимум или максимум |
| `any`, `all` | `global_any`, `global_all` | Для Python bool возвращается bool, для тензора — булев тензор той же формы |
| `broadcast` | `broadcast(value, src=0)` | Копия тензора указанного процесса |
| `gather` | `gather` | Список тензоров в порядке rank, включая свой |

Граф сохраняют только сумма и среднее. Вызывайте их backward на всех участниках.
`is_main_process()` подходит для выбора автора общего файла. Готовые метрики
уже выполняют нужные операции. Повторно суммировать их результаты не следует.

## Переход с 0.4.0 на 0.5.0


| Область | В 0.4.0 | В 0.5.0 |
|---|---|---|
| Анализ | Порядок зависимостей вычислялся ещё раз при запуске | `engine.analysis.setup_order` показывает фактический план |
| Контекст | Право изменения объекта можно было спутать с заменой | `mutates` разрешает `context.mutable(key)`, для присваивания чужого ключа требуется `updates` |
| Сигналы | Вложенный сигнал мог прийти второму слушателю раньше исходного | Сначала все получают исходное событие, затем вложенное |
| Неполный батч | Часть данных могла остаться от прошлой итерации | Ошибка до публикации набора полей, курсор встроенного источника остаётся на месте |
| Полный снимок | Сохранение на `optimizer_step` могло опередить обновление счётчиков | Задайте `signal="step_finalized"` или оставьте стандартный `run_end` |
| Веса | Форма `[B, 1]` могла развернуть веса на две оси | Для sample_weight передавайте число или `[B]`, для case_class_weight число или `[B,C]` |
| CLI | При чтении файла `--steps 1` мог игнорироваться | Флаг заменяет `constants.max_steps` для этого запуска, без флага действует файл |

### Один seed на весь стандартный эксперимент

```python
from starling_ml import get_config

# Раньше при редактировании уже готового словаря
cfg = get_config("classification")
cfg["constants"]["seed"] = 91
cfg["modules"]["dataset"]["params"]["kwargs"]["seed"] = 91
cfg["modules"]["batch"]["params"]["seed"] = 91

# Теперь
cfg = get_config("classification")
cfg["constants"]["seed"] = 91
```

Оба поля теперь используют `$const:seed`. При желании можно заменить ссылку конкретным числом. В distillation параметры ученика и учителя независимы, устройство берётся из общей константы.

### Как читать loss

```python
from starling_ml import Engine, get_config

cfg = get_config("segmentation_validation", max_steps=2)
cfg["modules"]["optimizer"]["params"]["accumulation"] = 2
ctx = Engine(cfg).run().context.data

# Доступные прежде значения по-прежнему означают последний батч
print(ctx["train.loss"], ctx["validation.loss"])

# Итоги полного шага и валидационной выборки
print(ctx["optim.main.loss"], ctx["metrics.validation.loss"])
```

Старые YAML сохраняют явно указанные параметры и набор модулей. Новые поля появляются в свежих рецептах. Для собственного оптимизатора укажите `step_loss="optim.main.loss"` и добавьте ключ в `creates`. Для итоговой валидации добавьте ObjectiveMetric после вычисления loss, как в [шаблоне](configs/standard/segmentation_validation.yaml).

### Сохранение и завершение

```python
# Параметры модуля Checkpoint раньше
params = dict(path="step-{step}.pt", signal="optimizer_step")

# Теперь учитываем счётчики, контроллеры и назначенную на шаг валидацию
params = dict(path="step-{step}.pt", signal="step_finalized")
```

Проверенный сценарий восстановления использует одинаковый план и те же модули. Для прерванного запуска сохраняйте исходный конфиг вместе со снимком. При переходе между версиями изменились синтетические данные, валидационная выборка и состав некоторых рецептов. Перенос произвольного старого снимка в заново созданный рецепт не гарантируется. Для нового эксперимента с готовой моделью загрузите веса через её адаптер.

Ручной `engine.setup()` удобно выполнять внутри `with Engine(cfg) as engine`. Обычного `Engine(cfg).run()` достаточно, чтобы движок сам освободил ресурсы. Полный пример продолжения приведён в [описании шага](STEP_LIFECYCLE.md).

## 0.3 → 0.4

1. Старый `get_config()` и ручное добавление modules продолжают работать.
2. Для готового запуска используйте `get_experiment_config(..., monitoring=...)` или
   низкоуровневый `compose(recipe(...), monitoring_profile(...))`.
3. Новые Python-конфиги используют RunManager только для global step/stop, а переходы
   train/validation принадлежат PhaseManager. Legacy-поля `run.phase`,
   `run.validation_due` и старые lifecycle signals временно публикуются для совместимости.
4. Универсальные события: `phase_started`, `phase_step_end`, `phase_ended`,
   `phase_completed`; текущее состояние находится в `phase.name/index/step/cycle/due`.
5. Stateful metrics/losses следует создавать отдельно на фазу. `phase_module()` умеет
   развернуть `{phase}`-шаблон; validation class/params можно переопределить.
6. Профили логирования не входят в task recipe и не влияют на objective. `standard` —
   console/progress/text, `tracking` добавляет TensorBoard, ClearML выбирается явно.
7. `segmentation_validation` теперь публикует отдельные train/validation metrics и
   `validation.loss`; это добавляет ключи, но не меняет train objective.

## 0.2 → 0.3

До первого публичного релиза исправлено рабочее название: distribution
`starlilng-ml` → `starling-ml`, import `starlilng` → `starling_ml`. Старый import
не публиковался в PyPI и compatibility alias намеренно не добавляется, чтобы опечатка
не стала частью постоянного API.

1. Предпочтительный API — `from starling_ml import Engine, get_config, analyze_config`.
   Старый `load_engine(directory)` и четыре YAML сохранены.
2. Новые binary/overlap модули по умолчанию используют pair_mean; legacy pure
   `reduce_pointwise` сохраняет sample_mean. Старые результаты могут измениться,
   если число валидных классов между samples неодинаково. Укажите reducer явно.
3. Positive/negative binary coefficients — costs без автоматической нормировки.
   Alias positive_weight/negative_weight в BCE сохранён; новые конфиги используют cost.
   В overlap positive_weight/negative_weight означают внутренние weights TP/FP/FN.
4. Внешние present_weight/empty_weight появились непосредственно в overlap API.
   PresenceWeights + case_class_weight остаётся доступным. Не применяйте оба способа
   для одной и той же частотной компенсации случайно.
5. CE label_weight — совместимый alias label_cost, а не PyTorch weighted-mean denominator.
   Нормированную importance задавайте target-class element map. Focal p берётся из logits.
6. Default OptimizationManager accumulation_mode теперь exact. Для внешнего loss scalar
   задайте normalizer key с настоящим denominator или выберите micro_mean явно.
   Native losses и Mixer сохраняют Objective stats. Exact удерживает graphs до backward.
7. Checkpoint теперь полный; старый weights-only формат доступен через full_state=False.
   Legacy snapshots не восстанавливают полный 0.3 run state. Сохраняйтесь на optimizer boundary.
8. После run Engine закрыт; для resume создайте новый Engine и load_checkpoint.
9. Контракты поддерживают mutates. Старые reads-only model contracts получают предупреждение,
   не автоматическое изменение прав.
10. Для DatasetStats указывайте sample_unit='patch' при нарезке patches. Negative patch
    не является доказательством negative study. Legacy FrequencyWeights остаётся, но
    предпочтителен DatasetWeights с явной missing policy.
11. Optional dependencies не нужны для обычного import; detection examples требуют scipy.
    Стандартные конфиги находятся внутри Python-пакета и доступны после установки wheel.

Новая нормировка — намеренное изменение objective, не только rename параметров.
Перед переносом важного эксперимента сравните loss и gradients на фиксированном batch.
