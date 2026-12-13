import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

from src.config import Config

SPLIT_KEYS = ("train", "val", "test")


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


def read_split(path, n_images):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; create it with: python -m src.main split --out {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    idx = {k: np.asarray(raw[k], dtype=np.int64) for k in SPLIT_KEYS}

    all_idx = np.concatenate([idx[k] for k in SPLIT_KEYS])
    if len(all_idx) != n_images or len(np.unique(all_idx)) != n_images:
        raise ValueError("split must cover every image exactly once")
    if all_idx.min() < 0 or all_idx.max() >= n_images:
        raise ValueError("split has indices outside the dataset")

    return idx


def split_train_val_test(*, data_train, data_eval, split_path):
    idx = read_split(split_path, n_images=len(data_eval))

    return {
        "train": Subset(data_train, idx["train"]) if data_train is not None else None,
        "val": Subset(data_eval, idx["val"]),
        "test": Subset(data_eval, idx["test"]),
        "n_classes": len(data_eval.categories),
        "class_names": data_eval.categories,
    }
