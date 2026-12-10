import os

from PIL import Image
import numpy as np
import pytest
import torch

from src.config import Config
from src.dataset import load_caltech
from src.split import split_indices, split_train_val_test


IMAGE_SIZE = 224
N_CLASSES = 101


@pytest.fixture()
def caltech_datasets():

    data_train = load_caltech(
        path="./datasets",
        size=IMAGE_SIZE,
        download=True,
        train=True,
    )
    data_eval = load_caltech(
        path="./datasets",
        size=IMAGE_SIZE,
        download=True,
        train=False,
    )

    return data_train, data_eval


@pytest.fixture
def split_config():
    cfg = Config(
        device="cpu",
        seed=127,
        val_size_split=0.15,
        test_size_split=0.15,
    )

    return cfg


@pytest.fixture
def sample_image():
    height, width = 300, 400
    y, x = np.mgrid[0:height, 0:width]

    image = np.stack(
        (
            x % 256,
            y % 256,
            (x + y) % 256,
        ),
        axis=-1,
    ).astype(np.uint8)

    return Image.fromarray(image, mode="RGB")
