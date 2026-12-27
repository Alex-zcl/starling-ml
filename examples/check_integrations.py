"""Два CPU-обновления на синтетических входах. Веса и данные из сети не нужны."""

import os
from tempfile import TemporaryDirectory

import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from starling_ml import Engine, Module, get_config
from starling_ml.core.context import Context


def model(cfg, path, **params):
    cfg["modules"]["model"] = {"class": path, "params": dict(output="model.raw", **params)}


class StepLosses(Module):
    """Слушатель видит каждое успешное обновление, включая последнее."""

    def setup(self):
        self.losses = []

    def reaction(self, signal, source=None, **payload):
        if signal == "optimizer_step":
            self.losses.append(self.context["optim.main.loss"].item())


def exercise(title, cfg):
    cfg["modules"]["history"] = {"class": "__main__.StepLosses"}
    cfg["contracts"]["history"] = {"reads": ["optim.main.loss"]}
    with Engine(cfg) as e:
        e.setup()
        m = e.context.data["model.raw"]
        before = [p.detach().clone() for p in m.parameters()]
        e.run()
    losses = e.modules["history"].losses
    changed = sum(not torch.equal(p, q) for p, q in zip(before, m.parameters(), strict=True))
    print(
        title,
        type(m).__name__,
        sum(p.numel() for p in m.parameters()),
        "loss",
        losses,
        "tensors changed",
        changed,
    )
    assert e.context.data["optim.main.step"] == e.context.data["run.step"] == len(losses) == 2
    assert torch.tensor(losses).isfinite().all() and changed > 0


def segmentation(name):
    cfg = get_config("segmentation", max_steps=2)
    cfg["modules"]["dataset"]["params"]["kwargs"].update(spatial=[64, 64], size=4)
    cfg["modules"]["batch"]["params"]["batch_size"] = 2
    if name == "SMP":
        model(
            cfg,
            "starling_ml.integrations.smp.SMPModel",
            architecture="fpn",
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=1,
            classes=3,
        )
    else:
        model(
            cfg,
            "starling_ml.integrations.monai.MonaiNetwork",
            network_class="UNet",
            spatial_dims=2,
            in_channels=1,
            out_channels=3,
            channels=[4, 8, 16],
            strides=[2, 2],
        )
    exercise(name, cfg)


def diffusion():
    cfg = get_config("diffusion", max_steps=2)
    # Берём 2D-картинку вместо вектора. Шум создаёт штатный модуль Starling ML.
    cfg["modules"]["dataset"]["params"]["kwargs"].update(task="segmentation", spatial=[8, 8])
    cfg["modules"]["model"]["params"].update(
        factory="diffusers.UNet2DModel",
        kwargs={
            "sample_size": 8,
            "in_channels": 1,
            "out_channels": 1,
            "layers_per_block": 1,
            "block_out_channels": [8, 16],
            "norm_num_groups": 4,
            "down_block_types": ["DownBlock2D"] * 2,
            "up_block_types": ["UpBlock2D"] * 2,
        },
    )
    cfg["modules"]["forward"] = {
        "class": "starling_ml.integrations.diffusers.DiffusionModelForward",
        "params": {
            "model": "$ctx:model.instance",
            "sample": "batch.noisy",
            "timesteps": "batch.timesteps",
            "output": "model.output",
        },
    }
    exercise("Diffusers", cfg)


class SyntheticVLM(Module):
    def __call__(self):
        # Два изображения и фиктивные токены с маркерами изображения. Без процессора и токенизатора.
        labels = torch.tensor([[6, 7, 2], [9, 4, 2]])
        self.context["batch.tokens"] = (labels != -100).sum()
        self.context["batch.hf"] = {
            "input_ids": torch.tensor([[0, 40, 40, 5, 2], [0, 40, 40, 7, 2]]),
            "attention_mask": torch.ones(2, 5, dtype=torch.long),
            "pixel_values": torch.rand(2, 3, 32, 32),
            "labels": labels,
        }


def florence():
    from transformers import Florence2Config, Florence2ForConditionalGeneration

    torch.manual_seed(42)
    # Уменьшаем глубину и ширину, сохраняем обе части архитектуры Florence-2.
    spec = Florence2Config(
        image_token_id=40,
        text_config={
            "vocab_size": 64,
            "d_model": 32,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "encoder_attention_heads": 4,
            "decoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "decoder_ffn_dim": 64,
            "max_position_embeddings": 32,
            "use_cache": False,
        },
        vision_config={
            "depths": [1] * 4,
            "embed_dim": [8, 16, 24, 32],
            "num_heads": [1, 2, 3, 4],
            "num_groups": [1, 2, 3, 4],
            "window_size": 2,
            "projection_dim": 32,
            "drop_path_rate": 0.0,
        },
    )
    with TemporaryDirectory() as folder:
        Florence2ForConditionalGeneration(spec).save_pretrained(folder)
        cfg = get_config("classification", max_steps=2)
        for k in ("dataset", "move_input", "move_target", "loss"):
            del cfg["modules"][k], cfg["contracts"][k]
        cfg["modules"]["batch"] = {"class": "__main__.SyntheticVLM"}
        cfg["contracts"]["batch"] = {"creates": ["batch.hf", "batch.tokens"]}
        # Florence возвращает среднее по размеченным токенам.
        cfg["modules"]["optimizer"]["params"]["normalizer"] = "batch.tokens"
        cfg["contracts"]["optimizer"]["reads"].append("batch.tokens")
        model(
            cfg,
            "starling_ml.integrations.transformers.HFAutoModel",
            pretrained=folder,
            auto_class="AutoModelForImageTextToText",
            local_files_only=True,
        )
        cfg["modules"]["forward"] = {
            "class": "starling_ml.integrations.transformers.HFForward",
            "params": {
                "model": "$ctx:model.instance",
                "inputs": "batch.hf",
                "output": "model.hf_output",
                "outputs": {"train.loss": "loss"},
            },
        }
        cfg["contracts"]["forward"] = {
            "reads": ["batch.hf", "model.instance"],
            "mutates": ["model.instance"],
            "creates": ["model.hf_output", "train.loss"],
        }
        body = cfg["pipeline"][-1]["while"]["body"]
        body[:] = [s for s in body if s.get("call") not in {"move_input", "move_target", "loss"}]
        exercise("HF Florence-2 tiny", cfg)


def surface():
    from starling_ml.modules.geometry.surfaces import BuildSurface

    ctx = Context({}, {"m": {"creates": ["volume", "surface.vertices", "surface.faces"]}}).view("m")
    ctx["volume"] = torch.zeros(8, 8, 8)
    ctx["volume"][2:6, 2:6, 2:6] = 1
    m = BuildSurface(ctx)
    m.setup(volume="volume")
    m()
    print("marching cubes", ctx["surface.vertices"].shape, ctx["surface.faces"].shape)
    assert len(ctx["surface.faces"]) > 0


if __name__ == "__main__":
    torch.set_num_threads(1)
    for check in [
        florence,
        diffusion,
        lambda: segmentation("MONAI"),
        lambda: segmentation("SMP"),
        surface,
    ]:
        check()
