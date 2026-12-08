import argparse


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")

    return parsed


def build_parser() -> None:
    ci = argparse.ArgumentParser(add_help=False)

    parser = argparse.ArgumentParser(prog="python -m src.main")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser(
        "run",
        help="full demo: train, evaluate, plot"
    )
    p.add_argument(
        "--custom",
        action="store_true",
        help="run the custom CNN trained from scratch",
    )
    p.add_argument(
        "--feature",
        action="store_true",
        help="run the pretrained feature-extraction experiment",
    )
    p.add_argument(
        "--fine-tune",
        dest="fine_tune",
        action="store_true",
        help="run the pretrained ResNet fine-tuning experiment",
    )
    p.add_argument(
        "--seed",
        type=_positive_int,
        default=1,
        metavar="N",
        help=(
            "number of runs to execute (uses run seeds 1 through N; "
            "default: 1)"
        ),
    )

    p = sub.add_parser(
        "split",
        help="write the train/validation/test"
    )
    p.add_argument("--out", required=True)

    p = sub.add_parser(
        "train",
        help="train the model and save a checkpoint"
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="tiny, fast run for CI"
    )
    p.add_argument("--out", required=True)

    p = sub.add_parser(
        "evaluate",
        help="evaluate a checkpoint on the test set"
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--metrics-out", required=True)

    return parser


def parse_args(argv=None):
    args = build_parser().parse_args(argv)

    return args
