from dataclasses import replace
import sys

import torch

from src.cli import parse_args
from src.config import get_config
from src.helper import prepare_output_path

SEEDS = (1, 2, 3)


def run():
    cfg = get_config()

    for seed in SEEDS:
        cfg = replace(cfg, seed=seed)


def command_train(out, is_smoke=False):
    out = prepare_output_path(out)

    if is_smoke:
        cfg = get_config(is_smoke=True)
    else:
        cfg = get_config()


def command_evaluate(checkpoint, out):
    checkpoint_path = Path(checkpoint)
    out = prepare_output_path(out)

    cfg = get_config()


def command_split(out):
    out = prepare_output_path(out)

    cfg = get_config()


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
