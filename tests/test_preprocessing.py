import numpy as np
import pytest
import torch
from torchvision.models import ResNet50_Weights
from torchvision.transforms import v2

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, eval_tf, train_tf


IMAGE_SIZE = 224
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


def test_eval_transform_is_deterministic(sample_image):
    img1 = eval_tf(IMAGE_SIZE)(sample_image)
    img2 = eval_tf(IMAGE_SIZE)(sample_image)

    assert img1.shape == img2.shape
    assert torch.allclose(img1, img2)


def test_eval_transform_should_match_published_resnet50_weights(sample_image):
    expected_image = WEIGHTS.transforms()(sample_image)
    actual_image = eval_tf(IMAGE_SIZE)(sample_image)

    assert torch.allclose(
        actual_image,
        expected_image,
        rtol=0,
        atol=1e-5,
    )


def test_eval_transform_should_return_expected_image_shape(sample_image):
    image = eval_tf(IMAGE_SIZE)(sample_image)

    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert image.dtype == torch.float32
    assert torch.isfinite(image).all()


def test_imagenet_normalization_should_match_published_weights():
    weights_transform = WEIGHTS.transforms()

    assert IMAGENET_MEAN == pytest.approx(weights_transform.mean)
    assert IMAGENET_STD == pytest.approx(weights_transform.std)


def test_training_transform_should_apply_random_augmentation():
    transform = train_tf(IMAGE_SIZE)

    assert any(
        isinstance(operation, v2.RandomResizedCrop)
        for operation in transform.transforms
    )
    assert any(
        isinstance(operation, v2.RandomHorizontalFlip)
        for operation in transform.transforms
    )
