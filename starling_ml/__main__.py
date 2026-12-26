"""CLI использует тот же конфиг и анализ, что и обычный Python-запуск."""

import argparse

from . import Engine, STANDARD_CONFIGS, analyze_config, get_config, read_config
from .core.validation import refs


def main():
    parser = argparse.ArgumentParser(description="Анализ и запуск Starling ML")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", help="Единый YAML или каталог четырёх YAML")
    source.add_argument("--recipe", choices=STANDARD_CONFIGS, default="segmentation")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--steps", type=int, help="Переопределить constants.max_steps")
    args = parser.parse_args()
    config = read_config(args.config) if args.config else get_config(args.recipe)

    # Без флага сохраняем лимит из файла. Не перезаписываем YAML на диске.
    if args.steps is not None:
        if args.steps < 0:
            parser.error("--steps должен быть неотрицательным")
        if "max_steps" not in refs(config, "$const:"):
            parser.error("--steps требует ссылки на $const:max_steps в конфиге")
        config.setdefault("constants", {})["max_steps"] = args.steps

    if args.analyze_only:
        report = analyze_config(config)
        print(report)
        report.raise_for_errors()
        return

    engine = Engine(config)
    print(engine.analysis)
    engine.run()
    print(f"Завершено optimizer steps: {engine.context.data.get('run.step', 'n/a')}")


if __name__ == "__main__":
    main()
