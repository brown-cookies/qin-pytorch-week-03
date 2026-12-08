import os

import numpy as np
import pytest
import torch

from src.config import Config
from src.dataset import load_caltech
from src.split import split_indices, split_train_val_test


IMAGE_SIZE = 224
N_CLASSES = 101
N_IMAGES = 8677


def test_dataset_should_not_be_empty(caltech_datasets):
    data_train, data_eval = caltech_datasets

    assert len(data_train) > 0
    assert len(data_eval) > 0


def test_dataset_labels_contains_101_categories(caltech_datasets):
    data_train, data_eval = caltech_datasets

    assert len(data_train.categories) == N_CLASSES
    assert len(data_eval.categories) == N_CLASSES


def test_dataset_should_have_expected_images(caltech_datasets):
    data_train, data_eval = caltech_datasets

    assert len(data_train) == N_IMAGES
    assert len(data_eval) == N_IMAGES

    assert len(data_train.y) == N_IMAGES
    assert len(data_eval.y) == N_IMAGES


def test_train_and_eval_datasets_have_matching_order_and_labels(caltech_datasets):
    data_train, data_eval = caltech_datasets

    assert data_train.categories == data_eval.categories
    np.testing.assert_array_equal(data_train.y, data_eval.y)


def test_train_and_eval_transforms_return_expected_image_shape(caltech_datasets):
    data_train, data_eval = caltech_datasets

    train_image, train_label = data_train[0]
    eval_image, eval_label = data_eval[0]

    for image in (train_image, eval_image):
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
        assert image.dtype == torch.float32
        assert torch.isfinite(image).all()
