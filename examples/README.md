# Учебные запуски Starling ML

Из корня репозитория установите библиотеку. Дополнительные зависимости можно выбирать по отдельности.

```bash
python -m pip install -e '.[detection,tracking]'
python run_demo.py
python examples/quickstart.py
```

## От готового конфига к своему эксперименту

```python
from starling_ml import Engine, get_config, save_config

cfg = get_config("segmentation_validation", max_steps=4)
cfg["constants"]["seed"] = 91
cfg["modules"]["optimizer"]["params"].update(lr=3e-4, accumulation=2)
cfg["modules"]["phase"]["params"].update(validate_every=2, validate_at_start=False)
save_config(cfg, "experiment.yaml")

engine = Engine(cfg).run()
print(engine.context.data["run.step"])                 # 4 обновления
print(engine.context.data["run.validation_index"])     # 2 валидации
print(engine.context.data["metrics.validation.loss"])  # всё последнее окно
```

Тот же файл можно проверить и запустить из терминала. Флаг меняет лимит только для текущего запуска.

```bash
python -m starling_ml --config experiment.yaml --analyze-only
python -m starling_ml --config experiment.yaml --steps 2
```

## Titanic

[train_titanic.py](train_titanic.py) заменяет источник и число выходов MLP. Локальный CSV должен содержать Pclass, Sex, Age, Fare и Survived. Без аргумента скрипт создаёт восемь искусственных строк. Два шага проверяют чтение таблицы и обучение. Для оценки качества нужна отдельная выборка.

```bash
python examples/train_titanic.py
python examples/train_titanic.py path/to/train.csv
```

## Сегментация, генерация и Florence-2

[check_integrations.py](check_integrations.py) выполняет по два обновления на CPU. Версии ниже соответствуют проверенному окружению Python 3.12 с PyTorch 2.8. Скрипт работает без доступа к хранилищам моделей после установки пакетов.

```bash
python -m pip install -e '.[surfaces]' 'transformers==4.57.3' 'monai==1.5.1' 'diffusers==0.35.2' 'segmentation-models-pytorch==0.5.0'
python examples/check_integrations.py
```

| Функция | Модель | Что заменяем в стандартной конфигурации |
|---|---|---|
| `segmentation("SMP")` | FPN с ResNet-18 | Фабрику модели и размер изображений |
| `segmentation("MONAI")` | Двумерная UNet | Фабрику и число каналов |
| `diffusion()` | Diffusers UNet2DModel | Модель, форму входа и извлечение поля sample |
| `florence()` | Уменьшенная Florence2ForConditionalGeneration | Источник токенов и изображений, загрузчик модели и forward |
| `surface()` | Marching cubes | Извлекаем треугольники из тестового объёма без обучения |

Пример Florence-2 создаёт маленькую модель со случайными весами, сохраняет её во временный каталог и загружает через адаптер Hugging Face. Токены подготовлены вручную. Полноразмерные веса, процессор, реальная разметка и метрики задачи в эту проверку не входят.

## Детекция

```bash
python examples/detection.py
```

[detection.py](detection.py) оставляет исходные логиты для loss. Модуль DecodeQueries берёт наиболее вероятный класс каждого запроса, отбрасывает фон и ответы с вероятностью ниже 0.3. Для масок используется порог 0.5 после sigmoid. Затем считаем AP при одном IoU 0.5 на последнем учебном батче. Для полноценной оценки собирайте все батчи отдельной валидации в DetectionMetrics. COCO mAP требует другого протокола оценки.

## Два процесса

```bash
python examples/check_launcher.py
python examples/check_ddp.py
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/train_distributed.py
```

Первый пример запускает два независимых эксперимента. Второй сравнивает loss и градиенты двух процессов Gloo с общим батчем. Третий запускает обучение одной модели через DDP. Для двух последних нужны разрешённые локальные сетевые соединения.
