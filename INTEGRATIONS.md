# Возможности и границы 0.7.0

| Область | Реализовано | Что подтверждено / что остаётся |
|---|---|---|
| Classification/regression | factories, shapes [B]/[B,C], CE/focal/MSE/L1, device | synthetic CPU training; segmentation confusion stats можно применять к multiclass classification |
| 2D/3D segmentation | BCE/CE/focal + overlap, void masks, dataset stats, training/validation | 2D/3D synthetic CPU; реальный датасет не предоставлен |
| MONAI | network/transform/sliding-window adapters с eval/no_grad | два шага MONAI UNet 2D. Валидация реальных томов не выполнялась |
| SMP | lazy model factory | FPN ResNet-18, два обновления на CPU со случайной инициализацией |
| NLP | causal token model, class_dim, ignore labels; HF processor/tokenizer/forward/generate | synthetic GRU training; tokenizer/padding/shift реальной модели должен задавать recipe |
| VLM / Florence | HF processor, model, forward, generate adapters | два шага уменьшенной Florence-2 на искусственных токенах и изображениях. Полноразмерное дообучение не проверялось |
| Diffusion | DDPM noise process, epsilon/sample/v targets, scheduler/model adapters | два шага Diffusers UNet2DModel. Обучение с текстовым условием не проверялось |
| GAN | два optimizer, detach, freeze/unfreeze, non-saturating BCE | synthetic CPU recipe; advanced GAN regularization не включена |
| Detection/instance | ragged collate, query model, Hungarian matching, class/box/mask loss | synthetic training; AP при одном IoU threshold; это не COCO mAP и не полный DETR/Mask R-CNN |
| Contrastive | Симметричный InfoNCE, две проекции, общие отрицательные примеры по выбору | На двух процессах CPU проверено совпадение loss с общим батчем при `global_negatives=True`. Для этого режима нужны локальные батчи одинаковой длины |
| Distillation | KL temperature, teacher detach, EMA module | synthetic CPU; task-specific teacher preprocessing остаётся в config |
| RL | categorical policy, PPO clipped objective, GAE, replay, Gymnasium boundary | contextual bandit recipe и GAE test; нет проверенного полного PPO rollout training loop |
| DDP | wrapper, sampler partition, stats all-reduce, metrics aggregation, единый каталог v2 и файлы v1 | обучение, метрики, GAN, сбой процесса и журналы с Gloo на двух процессах в CI. GPU/NCCL не проверены |
| Независимые эксперименты | spawn launcher, отдельный cwd/config/checkpoint | два процесса CPU проверены; devices/seed задаёт config |
| Resume | model/optimizer/scaler/modules/RNG + встроенный batch cursor | точное CPU совпадение с непрерывным запуском; arbitrary multi-worker data stream/env state не гарантируется |

## Журналы и артефакты

`monitoring_profile("clearml", clearml_task="trial")` создаёт собственную
задачу с заданным именем. Для подключения по ID используйте
`clearml_task_id="..."`. В `clearml_task` также можно передать внешний
Task. В конфиг попадает только его ID. При прямом создании логгера
`logger.setup(task=task)` использует объект без передачи дочерним процессам.
Внешний ресурс закрывает его владелец.

`resume` восстанавливает шаг эксперимента. Для подключения к прежнему
удалённому журналу явно задайте ID. Логгер передаёт глобальный шаг без
добавочного смещения. Выгрузка весов и снимков по умолчанию выключена.
Параметры `upload_models=True` и `upload_checkpoints=True` разрешают отправку
по событиям сохранения, включая последний снимок. Проверьте содержимое
каталога перед включением отправки. В DDP взаимодействие с SDK ведёт процесс 0.

## Optional dependencies

Extras в pyproject: detection, progress, tracking, smp, transformers, diffusers,
monai, nnunet, surfaces, all. Базовый пакет требует только torch и PyYAML.

Wrappers с **kwargs передают параметры upstream библиотеке. Анализатор проверяет
собственную границу, но не гарантирует совместимость всех версий optional API.
[Примеры с версиями пакетов и командами](examples/README.md) запускаются без скачивания весов.

## Ограничения распределённого запуска

На одной машине `launch` адаптирует стандартный рецепт. Каждый процесс хранит
полную копию обучаемой сети. Нужен одинаковый порядок общих шагов. Валидация
допускает разное число батчей. Буферы модели копируются с процесса 0 перед
валидацией, статистики BatchNorm при обучении остаются локальными.
Внешние источники отвечают за разбиение. Сохраняйте в пути снимка `{rank}`.
Примеры приведены в [руководстве по переходу](MIGRATION.md).

## Предоставление production recipe

Нужны реальные данные/доступ к модели, заявленная метрика, фиксированный набор
dependencies и отдельный end-to-end test. Не следует превращать таблицу adapters
в заявление о готовности произвольной задачи. Эти границы важны при передаче архива
следующему разработчику или другой модели.
