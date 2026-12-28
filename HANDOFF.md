# Передача проекта Starling ML 0.7.0

Рабочая ветка `develop/v0.7.0` ответвлена от `main` на `fa2b1f3`. Пакет называется `starling-ml`, импортируется как `starling_ml`. Версия в ветке подготовлена для проверки.

## Быстрый старт разработчика

```bash
python -m pip install -e '.[detection,tracking]'
python -m unittest discover -s tests -v
python run_demo.py
python -m starling_ml --recipe segmentation_validation --steps 2
python examples/check_launcher.py
python examples/check_ddp.py
python examples/check_control.py
python examples/check_resume.py
python examples/check_resume.py --world 2
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/check_recipes.py
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/train_distributed.py
```

Команды запускаются из корня проекта. Проверкам Gloo и torchrun нужны локальные сетевые сокеты. В CI они выполняются на двух CPU-процессах. Сборка выполняется через `python -m build`. Проверяйте установленный wheel из другого каталога, чтобы случайно не импортировать рабочую копию.

## Где менять поведение

| Задача | Файлы |
|---|---|
| Проверки и права | starling_ml/analysis.py, starling_ml/core/validation.py, starling_ml/core/context.py |
| События и выполнение | starling_ml/core/engine.py, starling_ml/modules/control/run.py, starling_ml/modules/control/phase.py |
| Стандартные конфиги | starling_ml/configs.py, starling_ml/recipes.py, configs/standard |
| Формулы и нормировка | starling_ml/ops, starling_ml/modules/losses, starling_ml/modules/metrics/objective.py |
| Состояние | starling_ml/checkpoint/, starling_ml/modules/monitoring/checkpoint.py, starling_ml/modules/saving/model.py |
| Несколько процессов | starling_ml/distributed.py, starling_ml/launcher.py |

Обновляя рецепты, синхронизируйте YAML и примеры. Их совпадение проверяет tests/test_examples.py. Проверки CI запускаются для main, веток develop и pull requests. Публикация релиза в GitHub запускает отдельный процесс отправки в PyPI. Для проверки ветки релиз не требуется.

Продолжение работы описано в [заметках](RESUME_NOTES.md). Для чтения кода также полезны [принятые решения](DECISIONS.md), [философия](PHILOSOPHY.md) и [отчёт](VALIDATION_REPORT.md).
