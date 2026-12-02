import numpy as np
import torch
from torch.utils.data import DataLoader


def make_loader(ds, batch_size=64, shuffle=False):
    ds_loader = DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
    )

    return ds_loader
