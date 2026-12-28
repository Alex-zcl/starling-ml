# Changelog

All notable changes are documented in this file. The project follows Semantic
Versioning and keeps release notes in GitHub Releases.

## 0.7.0 — подготовка в develop/v0.7.0

- Добавлены `launch(resume=...)`, запуск из сохранённого YAML и проверка совместимости до применения состояния. Сохранено чтение v1.
- CheckpointManager публикует единый каталог v2 с общей и локальными частями, историей и контрольными суммами. ModelSaver независимо экспортирует выбранные сети.
- Поддержаны управляемое завершение и запрос снимка с одного участника DDP. Состояние данных и RNG восстанавливается после инициализации.
- Для нового обучения доступны веса модели через pretrained. Подключение ClearML по ID и выгрузка артефактов задаются отдельно.
- Добавлена проверка непрерывного запуска и возобновления в новых процессах. См. [миграцию](MIGRATION.md).

## 0.6.0

- Добавлены `launch`, функции синхронизации и модуль `Synchronize`. Поддерживаются выбор GPU и запуск через torchrun на одной машине.
- Валидация распределена без повторов и потерь, в том числе при пустой локальной части. Итоговые потери и метрики используют общие статистики.
- Отдельная обёртка DDP для каждой обучаемой сети позволяет запускать GAN. Решение о пропуске шага принимается до обновления весов.
- В `exact` для внешней скалярной потери нужен явный знаменатель. При нечисловой потере с отключённым прерыванием сбрасывается всё окно накопления.
- Согласованы завершение фаз и остановка. Общие журналы ведёт процесс 0, файлы состояния сохраняют индексы процессов.
- DDP распознаёт наследников модулей. Для стороннего оптимизатора связь с сетью задаёт атрибут `ddp_model_arg`. Анализатор проверяет настройки `Synchronize`.
- После общей инициализации каждый процесс использует свой поток случайных чисел. После переполнения AMP отсчёт успешных обновлений начинается заново.
- Добавлено событие `step_skipped`. Запросы остановки после пропуска и завершения шага согласуются до следующего батча.
- Для AP одинаковые оценки уверенности образуют один порог. Поддержаны пустые готовые части валидации и переход с распределённых снимков 0.5.0 на границе стандартной валидации. Подробности в [руководстве по переходу](MIGRATION.md).

## 0.5.0 — подготовлено в develop/v0.5.0

- Анализ параметров, ссылок, прав доступа и порядка setup выполняется до создания моделей. Ошибки в YAML и управляющих блоках больше не проходят незаметно.
- Сигналы обрабатываются по очереди. Согласованный снимок доступен на step_finalized. Освобождение ресурсов гарантировано и при ошибке setup или pipeline.
- Батч публикуется целиком. Встроенный источник проверяет параметры разбиения при продолжении.
- Исправлены формы весов, исключение невалидных меток, градиент focal при насыщении, проверки детекции и итоговые потери за окно оптимизации и валидацию.
- Стандартные конфиги используют общий seed, отдельные выборки обучения и валидации, независимые настройки ученика и учителя. CLI учитывает явный --steps при чтении YAML.
- Добавлены примеры от табличной классификации до уменьшенной Florence-2 и проверка Gloo на двух CPU-процессах в CI.

Подробные примеры изменений есть в [руководстве по миграции](MIGRATION.md).

## 0.4.0 — 2026-09-25

- Split global run lifecycle from train/validation transitions with the new
  phase-neutral RunManager and explicit PhaseManager.
- Added strict `ConfigFragment` composition, ready experiment configs and reusable
  monitoring profiles without silent last-write-wins overrides.
- Added phase template expansion for independent stateful train/validation modules,
  including different module classes or parameters per phase.
- Added a shared run directory, UTF-8 text logs, robust nested tqdm progress and
  phase-aware console, TensorBoard and ClearML scalar selection.
- Extended the segmentation validation recipe with independent train/validation
  metrics and a separately configurable validation objective.
- Preserved the 0.3 low-level config API, lifecycle fields/signals and checkpoint resume.

## 0.3.0 — 2026-09-24

First public release of Starling ML.

- Added the public `Engine(config)` API, editable standard configurations and
  the non-mutating configuration analyzer.
- Separated masks, importance weights and error costs across pointwise and
  overlap objectives.
- Added exact sufficient-statistics accumulation, full-state checkpoints and
  deterministic resume for the built-in batch source.
- Added fifteen executable synthetic recipes, including segmentation,
  language modeling, diffusion, GAN, detection and reinforcement-learning
  primitives.
- Added optional wrappers for SMP, MONAI, Transformers, Diffusers, nnU-Net and
  experiment trackers.
- Added CPU regression tests and explicit validation limits for DDP, CUDA and
  pretrained integrations.

The pre-release package was internally spelled `starlilng-ml`. Before the
first public publication it was renamed to distribution `starling-ml` and
Python package `starling_ml`.
