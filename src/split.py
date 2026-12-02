import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

from src.config import Config


def split_indices(*, labels, val_split: float, test_split: float, seed: int):
    indices = np.arange(len(labels))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_split,
        random_state=seed,
        stratify=labels
    )

    val_fraction = val_split / (1 - test_split)

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_fraction,
        random_state=seed,
        stratify=labels[train_val_idx]
    )

    return {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }


def split_train_val_test(*, data, cfg: Config):
    labels = np.array(data.y)

    split = split_indices(
        labels=labels,
        val_split=cfg.val_size_split,
        test_split=cfg.test_size_split,
        seed=cfg.seed,
    )

    return {
        "train": Subset(data, split["train"]),
        "val": Subset(data, split["val"]),
        "test": Subset(data, split["test"]),
        "class_names": data.categories,
        "n_classes": len(data.categories),
    }
