import json
from pathlib import Path


def export_json(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=4), encoding="utf-8")


def plot_history(history, fig_path, show) -> None:
    """Plot training loss, validation loss, and validation accuracy history"""

    train_loss = results["train_loss_per_epoch"]
    val_loss = results["val_loss_per_epoch"]
    val_acc = results["val_acc_per_epoch"]

    epochs = range(1, len(train_loss) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

    ax_loss.plot(epochs, train_loss, label="train loss", marker="o", ms=3)
    ax_loss.plot(epochs, val_loss,   label="val loss",   marker="o", ms=3)
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_acc.plot(epochs, val_acc, label="val accuracy", color="tab:green",
                marker="o", ms=3)
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("Validation accuracy")
    ax_acc.set_ylim(0, 1)
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    fig.tight_layout()

    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, filename)
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"saved figure to {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def prepare_output_path(out) -> Path:
    """Prepare the output directory"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def print_numbers(results) -> None:
    """Plot the numbers given in formatted manner for ease reading"""
    ...
