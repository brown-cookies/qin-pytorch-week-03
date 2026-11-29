import torch

from src.helper import prepare_output_path


def save_checkpoint(*, epoch, model, optim, scaler, history, best_val_loss, path, name):
    directory = prepare_output_path(path)

    ckpt_path = directory / name

    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optim.state_dict(),
        "history": history,
        "best_val_loss": best_val_loss,
        "rng_state": torch.get_rng_state(),
        "scaler": scaler,
    }

    torch.save(state, ckpt_path)


def load_checkpoint(*, model, optim, path, name):
    ckpt_path = Path(path) / name

    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(ckpt["model"])
    optim.load_state_dict(ckpt["optimizer"])

    return ckpt
