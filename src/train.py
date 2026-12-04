import time

import torch

from src.checkpoint import save_checkpoint, load_checkpoint
from src.config import Config


def _calculate_val_loss_acc(*, model, val_loader, criterion, device):
    """For calculating validation loss, and accuracy per epoch"""
    model.eval()

    total_val_loss = 0.0
    total_val_acc = 0
    val_n = 0

    with torch.no_grad():

        for X, y in val_loader:
            X = X.to(device)
            y = y.to(device)

            z = model(X)
            loss = criterion(z, y)
            preds = z.argmax(dim=1)
            acc = (preds == y).sum().item()
            total_val_loss += (loss.item() * X.size(0))
            total_val_acc += acc
            val_n += X.size(0)

    val_loss = total_val_loss / val_n
    val_acc = total_val_acc / val_n

    return val_loss, val_acc


def _train_one_epoch(*, model, train_loader, optimizer, criterion, device):
    """Train the model for one epoch"""
    model.train()

    total_train_loss = 0.0
    train_n = 0

    t_start = time.perf_counter()

    for i, (X, y) in enumerate(train_loader):
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        z = model(X)
        loss = criterion(z, y)
        loss.backward()
        optimizer.step()

        total_train_loss += (loss.item() * X.size(0))
        train_n += X.size(0)

        if i % 16 == 0:
            elapsed = time.perf_counter() - t_start
            it_s = (i + 1) / elapsed if elapsed > 0 else 0.0
            print(f"  [{i:4d}/{len(train_loader)}] "
                  f"{elapsed:6.1f}s  {it_s:5.2f} it/s  "
                  f"loss={loss.item():.4f}", flush=True)

    train_loss = total_train_loss / train_n
    epoch_time = time.perf_counter() - t_start

    print(f"  epoch done in {epoch_time:.1f}s "
          f"({len(train_loader)} batches, "
          f"{len(train_loader)/epoch_time:.2f} it/s) "
          f"— train_loss={train_loss:.4f}", flush=True)

    return train_loss


def train_model(*, model, train_loader, val_loader, optimizer, criterion, resume=False, checkpoint_path, cfg: Config):
    """Train the entire model"""
    device = cfg.device
    seed = cfg.seed
    epochs = cfg.epochs
    lr = cfg.lr

    best_val_loss = float("inf")

    train_loss_per_epoch = []
    val_loss_per_epoch = []
    val_acc_per_epoch = []

    start = 0

    if resume:
        ckpt = load_checkpoint(
            model=model,
            optim=optimizer,
            path=checkpoint_path,
            name="last_run.pt"
        )

        last_epoch = ckpt["epoch"]
        train_loss_per_epoch = ckpt["history"]["train_loss_per_epoch"]
        val_loss_per_epoch = ckpt["history"]["val_loss_per_epoch"]
        val_acc_per_epoch = ckpt["history"]["val_acc_per_epoch"]
        best_val_loss = ckpt["best_val_loss"]
        rng_state = ckpt["rng_state"]

        torch.set_rng_state(rng_state)

        start = last_epoch + 1

    for epoch in range(start, epochs):
        print(f"Training at epoch: {epoch}")

        train_loss = _train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device
        )

        val_loss, val_acc = _calculate_val_loss_acc(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device
        )

        train_loss_per_epoch.append(train_loss)
        val_loss_per_epoch.append(val_loss)
        val_acc_per_epoch.append(val_acc)

        history = {
            "train_loss_per_epoch": train_loss_per_epoch,
            "val_loss_per_epoch": val_loss_per_epoch,
            "val_acc_per_epoch": val_acc_per_epoch,
        }

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                epoch=epoch,
                model=model,
                optim=optimizer,
                history=history,
                best_val_loss=best_val_loss,
                path=checkpoint_path,
                name="best_run.pt"
            )

        save_checkpoint(
            epoch=epoch,
            model=model,
            optim=optimizer,
            history=history,
            best_val_loss=best_val_loss,
            path=checkpoint_path,
            name="last_run.pt"
        )

    return history
