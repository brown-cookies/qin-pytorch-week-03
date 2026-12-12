from dataclasses import dataclass, replace
from typing import Literal

import torch


@dataclass(frozen=True, slots=True)
class Config:
    device: Literal["cpu", "cuda"] = "cpu"
    split_seed: int = 76
    seed: int = 42
    test_size_split: float = 0.15
    val_size_split: float = 0.15
    batch_size: int = 128
    epochs: int = 30
    lr: float = 0.01
    weight_decay: float = 0.01
    figures_path: str = "figures"


def get_config(*, is_smoke=False) -> Config:
    cfg = Config()

    if torch.cuda.is_available():
        cfg = replace(cfg, device="cuda")

    if is_smoke:
        cfg = replace(cfg, batch_size=46, epochs=1)

    return cfg
