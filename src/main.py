from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch
import torchvision

from src.baseline import (
    fit_dummy_classifier,
    evaluate_dummy_classifier,
    labels_from_subset
)
from src.checkpoint import load_checkpoint
from src.cli import parse_args
from src.config import get_config
from src.dataset import eval_tf, load_caltech, train_tf
from src.eval import evaluate_model
from src.helper import (
    export_json,
    plot_confusion,
    plot_history,
    prepare_output_path,
    print_numbers
)
from src.loader import make_loader
from src.model import (
    MyCNN,
    ResNetCustomCNNFE,
    ResNetCustomCNNFT
)
from src.split import split_indices, split_train_val_test
from src.train import train_model

ROOT_DATASET = "./datasets"
ROOT_SPLIT = "./split.json"

IMAGE_SIZE = 224

CUSTOM_CNN = "custom-cnn"
RESNET_CNN_FE = "resnet-cnn-fe"
RESNET_CNN_FT = "resnet-cnn-ft"

NUM_WORKERS = 4


def _set_random_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_selected_models(custom, feature, fine_tune):
    selected_models = []

    if custom:
        selected_models.append((CUSTOM_CNN, MyCNN))
    if feature:
        selected_models.append((RESNET_CNN_FE, ResNetCustomCNNFE))
    if fine_tune:
        selected_models.append((RESNET_CNN_FT, ResNetCustomCNNFT))

    if not selected_models:
        raise ValueError(
            "No model selected. Choose at least one of "
            "--custom, --feature, or --fine-tune."
        )

    return selected_models


def command_run(*, custom=False, feature=False, fine_tune=False, n_seed=1):
    cfg = get_config()

    selected_models = _get_selected_models(custom, feature, fine_tune)

    data_train = load_caltech(path=ROOT_DATASET, size=IMAGE_SIZE, train=True)
    data_eval = load_caltech(path=ROOT_DATASET, size=IMAGE_SIZE, train=False)

    for run_seed in range(1, n_seed + 1):
        cfg = replace(cfg, seed=run_seed)

        print(f"\n========== RUN SEED {run_seed}/{n_seed} ==========")

        split = split_train_val_test(
            data_train=data_train,
            data_eval=data_eval,
            split_path=ROOT_SPLIT
        )

        train_loader = make_loader(
            ds=split["train"],
            batch_size=cfg.batch_size,
            num_workers=NUM_WORKERS,
            persistent_workers=True,
            pin_memory=False,
            shuffle=True,
        )
        val_loader = make_loader(
            ds=split["val"],
            batch_size=cfg.batch_size,
            num_workers=NUM_WORKERS,
            persistent_workers=True,
            pin_memory=False,
            shuffle=False,
        )

        class_names = split["class_names"]
        n_classes = split["n_classes"]

        train_labels = labels_from_subset(split["train"])
        val_labels = labels_from_subset(split["val"])

        baseline = fit_dummy_classifier(
            train_labels=train_labels,
            random_state=run_seed,
        )

        baseline_metrics = evaluate_dummy_classifier(
            classifier=baseline,
            labels=val_labels,
            class_names=class_names,
        )

        print("\nTrivial Baseline:")
        print_numbers(baseline_metrics)

        for model_name, model_class in selected_models:
            print(f"\nTraining {model_name} | Seed {run_seed}")
            _set_random_seed(run_seed)

            checkpoint_path = f"runs/{model_name}/seed-{run_seed}"
            figure_path = str(
                Path(cfg.figures_path) /
                model_name /
                f"seed-{run_seed}"
            )
            model_cfg = replace(cfg, figures_path=figure_path)

            model = model_class(n_classes=n_classes).to(model_cfg.device)
            optimizer = torch.optim.AdamW(
                (p for p in model.parameters() if p.requires_grad),
                lr=model_cfg.lr,
                weight_decay=model_cfg.weight_decay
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
                cfg=model_cfg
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
                device=model_cfg.device
            )

            plot_history(
                history=history, fig_path=model_cfg.figures_path, show=False
            )
            plot_confusion(
                confusion=metrics["confusion"], class_names=class_names, fig_path=model_cfg.figures_path, show=False
            )
            print_numbers(metrics)


def command_train(out, is_smoke=False):
    out = prepare_output_path(out)

    if is_smoke:
        cfg = get_config(is_smoke=True)
    else:
        cfg = get_config()

    data_train = load_caltech(path=ROOT_DATASET, size=IMAGE_SIZE, train=True)
    data_eval = load_caltech(path=ROOT_DATASET, size=IMAGE_SIZE, train=False)

    split = split_train_val_test(
        data_train=data_train,
        data_eval=data_eval,
        split_path=ROOT_SPLIT
    )

    train_loader = make_loader(
        ds=split["train"],
        batch_size=cfg.batch_size,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
        pin_memory=False,
        shuffle=True,
    )

    val_loader = make_loader(
        ds=split["val"],
        batch_size=cfg.batch_size,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
        pin_memory=False,
        shuffle=False,
    )

    n_classes = split["n_classes"]

    model = MyCNN(n_classes=n_classes).to(cfg.device)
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
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    cfg = get_config()

    model_name = checkpoint_path.parent.parent.name

    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    tf = eval_tf(
        ckpt["image_size"],
        image_mean=ckpt["image_mean"],
        image_std=ckpt["image_std"]
    )

    data_eval = torchvision.datasets.Caltech101(
        root=ROOT_DATASET,
        download=False,
        transform=tf
    )

    split = split_train_val_test(
        data_train=None,
        data_eval=data_eval,
        split_path=ROOT_SPLIT
    )

    test_loader = make_loader(
        ds=split["test"],
        batch_size=cfg.batch_size,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
        pin_memory=False,
        shuffle=False,
    )

    class_names = split["class_names"]
    n_classes = split["n_classes"]

    if model_name == CUSTOM_CNN:
        model = MyCNN(n_classes=n_classes).to(cfg.device)
    elif model_name == RESNET_CNN_FE:
        model = ResNetCustomCNNFE(
            n_classes=n_classes,
            weights=None
        ).to(cfg.device)
    elif model_name == RESNET_CNN_FT:
        model = ResNetCustomCNNFT(
            n_classes=n_classes,
            weights=None
        ).to(cfg.device)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.load_state_dict(ckpt["model"])

    metrics = evaluate_model(
        model=model,
        loader=test_loader,
        class_names=class_names,
        device=cfg.device
    )

    export_json(out, metrics)

    print_numbers(metrics)


def command_split(out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    cfg = get_config()

    data = load_caltech(path=ROOT_DATASET, size=IMAGE_SIZE)

    y = np.array(data.y)

    split = split_indices(
        labels=y,
        val_split=cfg.val_size_split,
        test_split=cfg.test_size_split,
        seed=cfg.split_seed,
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
        command_run(
            custom=args.custom,
            feature=args.feature,
            fine_tune=args.fine_tune,
            n_seed=args.seed
        )
    elif args.command == "train":
        command_train(args.out, args.smoke)
    elif args.command == "evaluate":
        command_evaluate(args.checkpoint, args.metrics_out)
    elif args.command == "split":
        command_split(args.out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
