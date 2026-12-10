from dataclasses import replace

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from src.checkpoint import load_checkpoint, save_checkpoint
from src.config import Config
from src.dataset import eval_tf, IMAGENET_MEAN, IMAGENET_STD
from src.loader import make_loader
from src.train import train_model


N_CLASSES = 3
IMAGE_SIZE = 224


class TinyCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            # Convolution 1
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(8, track_running_stats=True),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution 2
            nn.Conv2d(8, 16, kernel_size=3),
            nn.BatchNorm2d(16, track_running_stats=True),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, n_classes),
        )

    def forward(self, X):
        return self.net(X)


def test_round_trip_weights_and_bias_match(tmp_path):
    torch.manual_seed(127)

    model = TinyCNN(n_classes=N_CLASSES)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.01
    )

    save_checkpoint(
        epoch=1,
        model=model,
        optim=optimizer,
        history={},
        best_val_loss=0.5,
        path=tmp_path,
        name="round_trip.pt",
    )

    torch.manual_seed(128)

    new_model = TinyCNN(n_classes=N_CLASSES)
    new_optimzer = torch.optim.AdamW(
        new_model.parameters(),
        lr=1e-3,
        weight_decay=0.01
    )

    ckpt = load_checkpoint(
        model=new_model,
        optim=new_optimzer,
        path=tmp_path,
        name="round_trip.pt"
    )

    weights = model.state_dict()
    new_weights = new_model.state_dict()

    assert weights.keys() == new_weights.keys()

    for name, weight in weights.items():
        torch.equal(weight, new_weights[name])


def test_resume_run_match_with_uninterrupted_run(tmp_path):
    # i = interrupted
    # u = uninterrupted
    # r = resumed

    lr = 0.01

    def init_everything(seed):
        torch.manual_seed(seed)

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

        model = TinyCNN(n_classes=N_CLASSES)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-3,
            weight_decay=0.01
        )
        criterion = torch.nn.CrossEntropyLoss()

        return model, optimizer, criterion, train_loader, val_loader

    cfg = Config(
        device="cpu",
        seed=127,
        batch_size=4,
        epochs=2,
        lr=lr,
        weight_decay=0.01,
    )

    # Train the first epoch, then stop.
    i_model, i_optim, i_criterion, i_train_loader, i_val_loader = (
        init_everything(127)
    )

    train_model(
        model=i_model,
        train_loader=i_train_loader,
        val_loader=i_val_loader,
        optimizer=i_optim,
        criterion=i_criterion,
        resume=False,
        checkpoint_path=tmp_path / "interrupted",
        cfg=replace(cfg, epochs=1),
    )

    # Train a fresh model uninterrupted for two epochs.
    u_model, u_optim, u_criterion, u_train_loader, u_val_loader = (
        init_everything(127)
    )

    train_model(
        model=u_model,
        train_loader=u_train_loader,
        val_loader=u_val_loader,
        optimizer=u_optim,
        criterion=u_criterion,
        resume=False,
        checkpoint_path=tmp_path / "uninterrupted",
        cfg=cfg,
    )

    # Reinitialize, load the interrupted checkpoint, and finish epoch two.
    r_model, r_optim, r_criterion, r_train_loader, r_val_loader = (
        init_everything(127)
    )

    train_model(
        model=r_model,
        train_loader=r_train_loader,
        val_loader=r_val_loader,
        optimizer=r_optim,
        criterion=r_criterion,
        resume=True,
        checkpoint_path=tmp_path / "interrupted",
        cfg=cfg,
    )

    uninterrupted_state = u_model.state_dict()
    resumed_state = r_model.state_dict()

    assert uninterrupted_state.keys() == resumed_state.keys()

    for name, uninterrupted_value in uninterrupted_state.items():
        assert torch.allclose(
            uninterrupted_value,
            resumed_state[name],
        )


def test_eval_transform_match_from_train_to_evaluate(tmp_path, sample_image):
    checkpoint_path = tmp_path / 'eval.pt'

    torch.save({
        "image_size": IMAGE_SIZE,
        "image_mean": IMAGENET_MEAN,
        "image_std": IMAGENET_STD,
    }, checkpoint_path)

    first_tf = eval_tf(IMAGE_SIZE)(sample_image)

    ckpt = torch.load(checkpoint_path, weights_only=True, map_location="cpu")

    second_tf = eval_tf(
        ckpt["image_size"],
        image_mean=ckpt["image_mean"],
        image_std=ckpt["image_std"]
    )(sample_image)

    assert torch.allclose(first_tf, second_tf)
