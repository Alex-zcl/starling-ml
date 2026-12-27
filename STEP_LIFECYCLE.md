# Один шаг обучения в Starling ML 0.6.0

В стандартном запуске `run.step` считает обновления, которые pipeline признал логическими шагами. `phase.step` относится к текущему окну обучения или валидации. Полный проход по данным не влияет на расписание.

```python
from starling_ml import Engine, get_config

cfg = get_config("segmentation_validation", max_steps=5)
cfg["modules"]["optimizer"]["params"]["accumulation"] = 2
cfg["modules"]["phase"]["params"].update(
    validate_every=2, validate_at_start=False, validate_at_end=True
)
ctx = Engine(cfg).run().context.data
assert ctx["optim.main.micro_step"] == 10
assert ctx["run.step"] == 5
assert ctx["run.validation_index"] == 3  # после шагов 2, 4 и 5
```

Если последняя периодическая валидация совпала с концом обучения, выполняется один проход. Стартовая валидация не добавляет шаг обучения. Длину проверки определяет конечный источник `validation_batch` с `cycle=False`. Для учебных данных можно изменить `validation_dataset.params.kwargs.size`.

## Кто принимает решение

| Момент | Действие |
|---|---|
| Обновлены параметры | OptimizationManager выставляет `did_step`, публикует loss окна и отправляет `optimizer_step` |
| Сработало условие в pipeline | `step_completed` передаёт управление RunManager. Он увеличивает `run.step` и отправляет `run_step_end` |
| Завершён шаг обучения | PhaseManager публикует `phase_step_end` и `train_step_end`. Расписания и слушатели могут отреагировать |
| Пора проверять | Завершается окно train. Начинается validation, источник сбрасывается, pipeline выполняет `iterate` до StopIteration |
| Данные проверки закончились | `phase_completed` приводит к `phase_ended` и `validation_end`. Метрики публикуют `metrics_ready`, возможен `stop_requested` |
| Согласованы все последствия шага | `step_finalized` приходит один раз, включая шаги без валидации |
| Эксперимент закончен | PhaseManager отправляет `phases_completed`. RunManager завершает запуск через `run_end` |

Сигналы обрабатываются последовательно в порядке объявления модулей. Новое событие из reaction ставится в конец очереди. Решение о переходе фазы принимается после обработки очереди. При ошибке в pipeline ресурсы освобождаются через `close()`, даже если `run_end` не наступил.

В DDP перед обновлением участники проверяют конечность потерь и градиентов.
При `fail_on_nonfinite=False` отменяется окно накопления. Такой вызов не даёт
события `optimizer_step` и не увеличивает `run.step`. При прерывании ошибка
передаётся средству запуска. При отмене окна основного оптимизатора стандартный
pipeline посылает `step_skipped`. В DDP процессы согласуют запросы остановки
также после обработчиков `step_finalized` и `step_skipped`, до следующего батча.
В старых YAML добавьте условие для `optim.main.skipped` из стандартного рецепта,
если нужна остановка при пропуске шага.

## Накопление градиента

- В режиме `exact` объединяются статистики. Графы микробатчей остаются в памяти до общего backward.
- В `micro_mean` каждый микробатч сразу вызывает backward с долей веса. Микробатчи имеют одинаковую важность даже при разных размерах.
- При неполном окне ручной pipeline должен передать `flush_optimization`. Политика `partial` выбирает ошибку, сброс или обновление через `error`, `drop`, `flush`. После обновления pipeline сам решает, нужно ли отправить `step_completed`.
- С несколькими оптимизаторами каждый имеет собственный префикс. В стандартном GAN логический шаг задаёт генератор. Накопление нескольких его графов в режиме `exact` несовместимо с обновлением дискриминатора между ними.
- При `fail_on_nonfinite=False` все процессы пропускают обновление конкретного оптимизатора. В GAN пропуск дискриминатора не отменяет обновление генератора. При пропуске генератора уже выполненное обновление дискриминатора сохраняется, а `run.step` остаётся прежним. Для контроля сравнивайте `optim.discriminator.step` и `optim.main.step`.
- При переполнении AMP масштаб уменьшается на всех процессах. Для следующего увеличения масштаба снова нужна полная серия успешных обновлений.

## Сохранение и продолжение

```python
from starling_ml import Engine, compose, get_config, module_fragment
from starling_ml.checkpoint import load_checkpoint

cfg = compose(
    get_config("segmentation_validation", max_steps=4),
    module_fragment(
        "save", "starling_ml.modules.monitoring.checkpoint.Checkpoint",
        {"path": "runs/step-{step}.pt", "signal": "step_finalized"},
        {"reads": ["run.step"]},
    ),
)
Engine(cfg).run()
continued = load_checkpoint(Engine(cfg), "runs/step-2.pt").run()
assert continued.context.data["run.step"] == 4
```

При восстановлении активного окна `run_resumed` сохраняет накопленные счётчики. Уже выполненная стартовая валидация не повторяется. Если увеличить лимит после полного завершения эксперимента, прежняя финальная валидация останется в истории. Это отдельный сценарий продления.

Для сохранения в конце подходит `run_end`. Ранние события вроде `optimizer_step` и `metrics_ready` отклоняются для полного снимка. Состояние стороннего модуля должно быть описано в его `state_dict` и `load_state_dict`. Для запуска с готовыми весами без продолжения укажите их в параметрах модели. Загружайте только доверенные файлы экспериментов.
