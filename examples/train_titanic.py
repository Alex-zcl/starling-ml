"""Два шага классификации на локальном Titanic train.csv или учебных строках."""

import argparse
import csv

import torch

from starling_ml import Engine, get_config


def passengers(path=None):
    if path:
        with open(path, newline="", encoding="utf-8-sig") as file:
            return [sample(row) for row in csv.DictReader(file)]
    # Искусственные строки нужны для автономного теста. Это не выдержка из Titanic.
    return [
        sample(
            dict(
                Pclass=i % 3 + 1,
                Sex="female" if i % 2 else "male",
                Age=18 + i,
                Fare=10 + i,
                Survived=i % 2,
            )
        )
        for i in range(8)
    ]


def sample(row):
    # Масштабы признаков и замены пропусков заданы явно для учебного примера.
    features = [
        float(row["Pclass"]) / 3,
        float(row["Sex"] == "female"),
        float(row["Age"] or 30) / 80,
        float(row["Fare"] or 0) / 100,
    ]
    return {"input": torch.tensor(features), "target": int(row["Survived"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", help="Путь к Titanic train.csv")
    args = parser.parse_args()
    cfg = get_config("classification", max_steps=2)
    # Меняем только источник и число выходов. Контракт батча остаётся прежним.
    cfg["modules"]["dataset"]["params"].update(
        factory="__main__.passengers", kwargs={"path": args.csv}
    )
    cfg["modules"]["model"]["params"]["kwargs"]["out_features"] = 2
    engine = Engine(cfg).run()
    ctx = engine.context.data
    print(
        args.csv or "Учебные строки",
        "шагов",
        ctx["run.step"],
        "loss",
        ctx["optim.main.loss"].item(),
    )
    assert ctx["optim.main.step"] == 2 and torch.isfinite(ctx["optim.main.loss"])
