import numpy as np
import torch
from torch.utils.data import DataLoader


def make_loader(ds, batch_size, num_workers, persistent_workers, pin_memory, shuffle):
    ds_loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        shuffle=shuffle,
    )

    return ds_loader
