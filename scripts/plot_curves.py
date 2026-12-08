"""Plot training curves for one or more runs: python -m scripts.plot_curves checkpoints/densenet checkpoints/hybrid"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, just write the file
import matplotlib.pyplot as plt

# One epoch line as printed by train.py, for runs that only have console output (e.g. a Colab notebook)
LOG_RE = re.compile(
    r"epoch\s+(\d+) \| lr (\S+) \| train loss (\S+) \| valid loss (\S+) \| token acc (\S+) \| exp rate (\S+)"
)


def load_run(path: Path):
    """Run folder with history.csv, or a text file of train.py output -> list of per-epoch dicts."""
    if path.is_dir():
        with open(path / "history.csv", newline="") as f:
            return [{k: float(v) for k, v in row.items() if v != ""} for row in csv.DictReader(f)]

    rows = {}
    for m in LOG_RE.finditer(path.read_text(encoding="utf-8")):
        epoch, lr, train_loss, valid_loss, token_acc, exp_rate = m.groups()
        # Keyed by epoch so a resumed run that reprints an epoch keeps only the latest one
        rows[int(epoch)] = {
            "epoch": int(epoch), "lr": float(lr), "train_loss": float(train_loss),
            "valid_loss": float(valid_loss), "valid_token_acc": float(token_acc), "valid_exp_rate": float(exp_rate),
        }
    if not rows:
        raise ValueError(f"No epoch lines found in {path}")
    return [rows[e] for e in sorted(rows)]


def parse_args():
    parser = argparse.ArgumentParser(description="Plot loss, token accuracy and ExpRate per epoch.")
    parser.add_argument(
        "runs", nargs="+", metavar="[LABEL=]PATH",
        help="run folder containing history.csv, or a .txt log of train.py output; label defaults to the name",
    )
    parser.add_argument("--out", default="deliverables/figures/training_curves.pdf", help="output file (.pdf or .png)")
    return parser.parse_args()


def main():
    args = parse_args()
    fig, (ax_loss, ax_acc, ax_exp) = plt.subplots(1, 3, figsize=(13, 3.6))

    for i, spec in enumerate(args.runs):
        label, _, path = spec.rpartition("=")
        path = Path(path)
        label = label or path.stem
        rows = load_run(path)
        epochs = [r["epoch"] for r in rows]
        color = f"C{i}"

        # Same color per run; solid = validation, dashed = training
        if all("train_loss" in r for r in rows):
            ax_loss.plot(epochs, [r["train_loss"] for r in rows], "--", color=color, label=f"{label} (train)")
        ax_loss.plot(epochs, [r["valid_loss"] for r in rows], "-o", ms=3, color=color, label=f"{label} (valid)")
        if all("train_token_acc" in r for r in rows):
            ax_acc.plot(epochs, [100 * r["train_token_acc"] for r in rows], "--", color=color)
        ax_acc.plot(epochs, [100 * r["valid_token_acc"] for r in rows], "-o", ms=3, color=color, label=label)
        ax_exp.plot(epochs, [100 * r["valid_exp_rate"] for r in rows], "-o", ms=3, color=color, label=label)

    for ax, title in [(ax_loss, "Cross-entropy loss"), (ax_acc, "Token accuracy (%)"), (ax_exp, "Valid ExpRate (%)")]:
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.xaxis.get_major_locator().set_params(integer=True)
    ax_loss.legend(fontsize=8)
    ax_exp.legend(fontsize=8)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
