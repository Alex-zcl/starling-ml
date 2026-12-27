"""torchrun --standalone --nproc-per-node=2 examples/train_distributed.py"""
import os

from starling_ml import get_config, launch


if __name__ == "__main__":
    config = get_config("classification", max_steps=2)
    engine = launch(config)
    assert engine.context.data["run.step"] == 2
    if int(os.environ.get("RANK", 0)) == 0:
        print("Completed 2 updates")
