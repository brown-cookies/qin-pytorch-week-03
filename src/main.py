from dataclasses import replace
from pathlib import Path
import sys

import torch

from src.checkpoint import load_checkpoint
from src.cli import parse_args
from src.config import get_config
from src.dataset import load_caltech
from src.eval import evaluate_model
from src.helper import export_json, plot_confusion, plot_history, prepare_output_path, print_numbers
from src.loader import make_loader
from src.model import EfficientNetCustomCNN, MyCNN, ResNetCustomCNN
from src.split import split_indices, split_train_val_test
from src.train import train_model

SEEDS = (1,)


def run():
    cfg = get_config()

    data_train = load_caltech(path="./datasets", size=224, train=True)
    data_eval = load_caltech(path="./datasets", size=224, train=False)

    for seed in SEEDS:
        cfg = replace(cfg, seed=seed)
        checkpoint_path = f"runs/resnet50-fe/{seed}"

        print(f"Training at seed: {seed}")

        split = split_train_val_test(
            data_train=data_train,
            data_eval=data_eval,
            cfg=cfg
        )

        train_loader = make_loader(
            ds=split["train"],
            batch_size=cfg.batch_size,
            num_workers=4,
            persistent_workers=True,
            pin_memory=False,
            shuffle=True,
        )
        val_loader = make_loader(
            ds=split["val"],
            batch_size=cfg.batch_size,
            num_workers=4,
            persistent_workers=True,
            pin_memory=False,
            shuffle=False,
        )
        test_loader = make_loader(
            ds=split["test"],
            batch_size=cfg.batch_size,
            num_workers=4,
            persistent_workers=True,
            pin_memory=False,
            shuffle=False,
        )

        class_names = split["class_names"]
        n_classes = split["n_classes"]

        model = EfficientNetCustomCNN(n_classes=n_classes).to(cfg.device)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay
        )
        criterion = torch.nn.CrossEntropyLoss()

        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            criterion=criterion,
            resume=False,
            checkpoint_path=checkpoint_path,
            cfg=cfg
        )

        # Load the best checkpoint
        ckpt = load_checkpoint(
            model=model,
            optim=optimizer,
            path=checkpoint_path,
            name="best_run.pt"
        )

        if history is None:
            history = ckpt["history"]

        metrics = evaluate_model(
            model=model,
            loader=val_loader,
            class_names=class_names,
            device=cfg.device
        )

        plot_history(
            history=history, fig_path=cfg.figures_path, show=False
        )
        plot_confusion(
            confusion=metrics["confusion"], class_names=class_names, fig_path=cfg.figures_path, show=False
        )
        print_numbers(metrics)


def command_train(out, is_smoke=False):
    out = prepare_output_path(out)

    if is_smoke:
        cfg = get_config(is_smoke=True)
    else:
        cfg = get_config()

    data_train = load_caltech(path="./datasets", size=224, train=True)
    data_eval = load_caltech(path="./datasets", size=224, train=False)

    split = split_train_val_test(
        data_train=data_train,
        data_eval=data_eval,
        cfg=cfg
    )

    train_loader = make_loader(
        ds=split["train"],
        batch_size=cfg.batch_size,
        num_workers=4,
        persistent_workers=True,
        pin_memory=False,
        shuffle=True,
    )

    val_loader = make_loader(
        ds=split["val"],
        batch_size=cfg.batch_size,
        num_workers=4,
        persistent_workers=True,
        pin_memory=False,
        shuffle=False,
    )

    n_classes = split["n_classes"]

    model = EfficientNetCustomCNN(n_classes=n_classes).to(cfg.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss()

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        resume=False,
        checkpoint_path=out,
        cfg=cfg
    )

    print("Training completed!")


def command_evaluate(checkpoint, out):
    checkpoint_path = Path(checkpoint)
    out = prepare_output_path(out)

    cfg = get_config()

    data = load_caltech(path="./datasets", size=224)

    split = split_train_val_test(data=data, cfg=cfg)

    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    test_loader = make_loader(
        ds=split["test"],
        batch_size=cfg.batch_size,
        num_workers=4,
        persistent_workers=True,
        pin_memory=False,
        shuffle=False,
    )

    class_names = split["class_names"]
    n_classes = split["n_classes"]

    model = EfficientNetCustomCNN(n_classes=n_classes).to(cfg.device)

    model.load_state_dict(ckpt["model"])

    metrics = evaluate_model(
        model=model,
        loader=test_loader,
        class_names=class_names,
        device=cfg.device
    )

    output = {
        "test_accuracy": metrics["accuracy"],
        "test_confusion": metrics["confusion"],
        "test_f1": metrics["f1"],
        "test_precision": metrics["precision"],
        "test_recall": metrics["recall"],
    }

    export_json(out, output)

    print("Evaluation on Test completed!")


def command_split(out):
    out = prepare_output_path(out)

    cfg = get_config()

    data = load_caltech(path="./datasets", size=224)

    y = data.y

    split = split_indices(
        labels=y,
        val_split=cfg.val_size_split,
        test_split=cfg.test_size_split,
        seed=cfg.seed,
    )

    split_data = {
        key: value.tolist()
        for key, value in split.items()
    }

    export_json(out, split_data)

    print("Split completed!")


def main(argv=None):
    """Entry point of the project."""

    args = parse_args(argv)

    if args.command == "run":
        run()
    elif args.command == "train":
        command_train(args.out, args.smoke)
    elif args.command == "evaluate":
        command_evaluate(args.checkpoint, args.metrics_out)
    elif args.command == "split":
        command_split(args.out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
