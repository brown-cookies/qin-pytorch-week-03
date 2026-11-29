import json
from pathlib import Path


def export_json(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=4), encoding="utf-8")


def plot_history(history) -> None:
    """Plot training loss, validation loss, and validation accuracy history"""
    ...


def prepare_output_path(out) -> Path:
    """Prepare the output directory"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def print_numbers(results) -> None:
    """Plot the numbers given in formatted manner for ease reading"""
    ...
