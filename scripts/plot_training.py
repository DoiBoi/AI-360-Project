"""Turn the saved training output into a CSV and plot it.

Run from the repo root with: python scripts/plot_training.py
Reads results/training_log.txt; each run in it starts with a "===== name =====" line.
"""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only saves files, no window needed
import matplotlib.pyplot as plt

RESULTS = Path("results")
FIELDS = ["run", "epoch", "lr", "train_loss", "valid_loss", "token_acc", "exp_rate", "train_time_s", "valid_time_s"]

HEADER = re.compile(r"=====\s*(.+?)\s*=====")
RESUMED = re.compile(r"Resumed from epoch (\d+) \(best valid loss ([\d.]+)\)")
EPOCH = re.compile(
    r"epoch\s+(\d+) \| lr (\S+) \| train loss (\S+) \| valid loss (\S+) \| token acc (\S+) \| exp rate (\S+)"
)
TIME = re.compile(r"time: train (\d+)s .*\| valid (\d+)s")

# run name in the log: (label, color, line style). Color = model, dashed = mini dataset
STYLES = {
    "densenet full": ("DenseNet (full)", "#257de0", "-"),
    "hybrid full": ("Hybrid (full)", "#f47230", "-"),
    "densenet mini": ("DenseNet (mini)", "#257de0", (0, (3, 1))),
    "hybrid mini": ("Hybrid (mini)", "#f47230", (0, (3, 1))),
}
PANELS = [
    ("train_loss", "Training loss (lower is better)"),
    ("valid_loss", "Validation loss (lower is better)"),
    ("token_acc", "Token accuracy (higher is better)"),
    ("exp_rate", "Exact match rate (higher is better)"),
]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def parse_log(path):
    rows, run = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := HEADER.search(line):
            run = m[1]
        elif (m := RESUMED.search(line)) and m[1] == "1":
            # Epoch 1 isn't in the log, but its valid loss is the best so far by definition
            rows.append({"run": run, "epoch": 1, "valid_loss": float(m[2])})
        elif m := EPOCH.search(line):
            rows.append({"run": run, "epoch": int(m[1]), **dict(zip(FIELDS[2:7], map(float, m.groups()[1:])))})
        elif m := TIME.search(line):
            rows[-1].update(train_time_s=int(m[1]), valid_time_s=int(m[2]))
    return rows


def plot(rows, path):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)

    for ax, (metric, title) in zip(axes.flat, PANELS):
        ends = []
        percent = metric in ("token_acc", "exp_rate")
        for run, (label, color, line) in STYLES.items():
            points = [(r["epoch"], r[metric]) for r in rows if r["run"] == run and metric in r]
            x, y = zip(*points)
            ax.plot(x, y, color=color, linewidth=2, linestyle=line, label=label)
            ax.plot(x[-1], y[-1], "o", color=color, markersize=7, markeredgecolor="white")
            ends.append((x[-1], y[-1], label))
        for x, y, label in ends:
            # Runs that stop at the same epoch end close together: higher one's label goes up, the other down
            others = [other_y for other_x, other_y, name in ends if other_x == x and name != label]
            shift = 0 if not others else 7 if y > others[0] else -7
            if not percent and "full" in label:
                shift -= 15  # keeps the labels off the mini loss curves
            ax.annotate(
                f"{label} {y:.1%}" if percent else f"{label} {y:.3f}", (x, y), xytext=(9, shift),
                textcoords="offset points", va="center", fontsize=9, color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            )
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, labelbottom=True)
        ax.set_xlim(0, 78)  # room on the right for the end labels
        ax.set_xticks(range(0, 51, 10))
        if percent:
            ax.set_ylim(0, 1.08)  # headroom for the labels near 100%
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        else:
            ax.set_ylim(0.5, 3.25)  # same scale for both losses
    for ax in axes[1]:
        ax.set_xlabel("Epoch", color=MUTED)

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", ncols=4, handlelength=3, frameon=False)
    fig.text(
        0.012, 0.012,
        "Labels show the last epoch. Mini = 4,000 training / 1,000 validation images; full = 229,864 / 15,674. "
        "Each run is scored on its own validation set.",
        fontsize=9, color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95), h_pad=2)
    fig.savefig(path, dpi=200)


def plot_loss(rows, run, path):
    """Training and validation loss of a single run."""
    rows = [r for r in rows if r["run"] == run]
    last_epoch = rows[-1]["epoch"]
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for metric, label, color in [("valid_loss", "Validation", "#f47230"), ("train_loss", "Training", "#257de0")]:
        x, y = zip(*[(r["epoch"], r[metric]) for r in rows if metric in r])
        ax.plot(x, y, color=color, linewidth=2, label=f"{label} loss")
        ax.plot(x[-1], y[-1], "o", color=color, markersize=7, markeredgecolor="white", clip_on=False)
        ax.annotate(
            f"{label} {y[-1]:.3f}", (x[-1], y[-1]), xytext=(9, 7 if metric == "valid_loss" else -7),
            textcoords="offset points", va="center", fontsize=9, color=INK,
        )

    ax.set_title(f"{STYLES[run][0]}: loss per epoch", loc="left", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("Loss", color=MUTED)
    ax.set_xlim(0, last_epoch)
    ax.set_xticks(range(0, last_epoch + 1, 10 if last_epoch > 20 else 1))
    # Runs on the same dataset share a scale; the full runs barely move on the mini one, so theirs is zoomed in
    ax.set_ylim((0.9, 1.55) if "full" in run else (0.75, 3.25))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(loc="upper right", facecolor="white", edgecolor="none", framealpha=1)
    fig.savefig(path, dpi=200, bbox_inches="tight")


def main():
    rows = parse_log(RESULTS / "training_log.txt")
    with open(RESULTS / "training_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, RESULTS / "training_curves.png")
    for run in STYLES:
        plot_loss(rows, run, RESULTS / f"loss_{run.replace(' ', '_')}.png")
    print(f"Saved {len(rows)} epochs to training_history.csv, plus the plots, in {RESULTS}/")


if __name__ == "__main__":
    main()
