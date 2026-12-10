import pytest

import torch
from torch.utils.data import TensorDataset

from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.loader import make_loader
from src.model import ResNetCustomCNNFE
from src.train import _train_one_epoch

N_CLASSES = 3
IMAGE_SIZE = 224


def init_everything():
    torch.manual_seed(0)

    images = torch.randn(12, 3, IMAGE_SIZE, IMAGE_SIZE)
    labels = torch.randint(0, N_CLASSES, (12,))

    train_dataset = TensorDataset(images[:8], labels[:8])
    val_dataset = TensorDataset(images[8:], labels[8:])

    train_loader = make_loader(
        ds=train_dataset,
        batch_size=4,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
        shuffle=True,
    )

    val_loader = make_loader(
        ds=val_dataset,
        batch_size=4,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
        shuffle=False,
    )

    model = ResNetCustomCNNFE(n_classes=N_CLASSES)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.01
    )
    criterion = torch.nn.CrossEntropyLoss()

    return model, optimizer, criterion, train_loader, val_loader


def test_frozen_params_are_unchanged_after_train():
    model, optimizer, criterion, train_loader, val_loader = init_everything()

    frozen_params = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }

    _train_one_epoch(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        device="cpu"
    )

    for name, params in frozen_params.items():
        after = dict(model.named_parameters())[name].detach()
        assert torch.equal(params, after), f"frozen param changed: {name}"
