"""Ablation study: train the hybrid with one thing changed at a time and compare: python -m scripts.ablate

Every variant in VARIANTS is the tuned config (configs/config.py) plus one change, trained on the mini dataset for a
few epochs and repeated for each seed. Variants are scored by their lowest validation loss, and the summary says
whether each one is clearly better, clearly worse, or within the noise between seeds.

Results are appended as they finish, so an interrupted study resumes where it stopped:
  results/ablation_epochs.csv   one row per epoch of every run
  results/ablation_runs.csv     one row per finished run (its best epoch)
  results/ablation_summary.csv  mean per variant, rewritten each time

All seeds of the first listed variants run first (seed 42 for every variant, then seed 43...), so stopping early still
leaves you a complete comparison for the seeds that finished. --report only prints the summary of what's logged.
"""
import argparse
import csv
import gc
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from configs import config as cfg
from scripts.evaluate import EditDistanceCounter
from scripts.train import MODELS, run_epoch
from src.data.dataset import build_dataloaders

"""
------------------------------------------------------------------------
VARIANTS: edit this to change what is ablated. Values are config.py names; anything not listed keeps its config.py value
------------------------------------------------------------------------
"""
VARIANTS = {
    "baseline": {},
    # Architecture
    "no_transformer_encoder": {"MODEL": "densenet"},  # the DenseNet model: same decoder, no encoder transformer
    "enc_layers_1": {"ENC_LAYERS": 1},
    "enc_layers_6": {"ENC_LAYERS": 6},
    "dec_layers_1": {"DEC_LAYERS": 1},
    "dec_layers_6": {"DEC_LAYERS": 6},
    "dense_layers_8": {"DENSE_LAYERS": 8},
    "growth_rate_12": {"GROWTH_RATE": 12},
    "d_model_128": {"D_MODEL": 128},
    # Data and training recipe
    "no_scale_aug": {"SCALE_AUG": None},
    "no_normalize": {"NORMALIZE": False},
    "no_label_smoothing": {"LABEL_SMOOTHING": 0.0},
    "no_dropout": {"ENC_DROPOUT": 0.0, "DEC_DROPOUT": 0.0},
    "no_weight_decay": {"WEIGHT_DECAY": 0.0},
}
BASE_MODEL = "hybrid"

# config.py as loaded, for every name a variant touches. Runs overwrite cfg, so each run starts from these.
BASELINE = {name: getattr(cfg, name) for overrides in VARIANTS.values() for name in overrides}
BASELINE["MODEL"] = BASE_MODEL

EPOCH_COLUMNS = [
    "variant", "seed", "epoch", "current_lr", "train_loss", "valid_loss", "token_acc",
    "exp_rate", "exp_rate_le1", "exp_rate_le2", "token_error_rate", "train_time_s", "valid_time_s",
]
RUN_COLUMNS = [
    "variant", "seed", "status", "best_epoch", "epochs_run", "valid_loss", "token_acc",
    "exp_rate", "exp_rate_le1", "exp_rate_le2", "token_error_rate", "time_s",
]


"""
------------------------------------------------------------------------
CSV HELPERS
------------------------------------------------------------------------
"""

def read_rows(path, columns):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise SystemExit(f"{path} has different columns than this script writes. Move or delete it.")
        return list(reader)


def write_rows(path, columns, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


def append_row(path, columns, row):
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, columns)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


"""
------------------------------------------------------------------------
ONE RUN
------------------------------------------------------------------------
"""

def run_one(variant, seed, args, device, epochs_path):
    """Train one variant with one seed. Returns the row for ablation_runs.csv."""
    for name, value in {**BASELINE, **VARIANTS[variant]}.items():
        setattr(cfg, name, value)
    cfg.SEED = seed
    cfg.seed_everything(seed)

    # Rows left by an interrupted run of this variant and seed, so rerunning it doesn't leave duplicates
    old = read_rows(epochs_path, EPOCH_COLUMNS)
    kept = [r for r in old if (r["variant"], r["seed"]) != (variant, str(seed))]
    if len(kept) != len(old):
        write_rows(epochs_path, EPOCH_COLUMNS, kept)

    loaders, vocab = build_dataloaders(
        cfg.DATA_DIR,
        batch_size=cfg.BATCH_SIZE,
        normalize=cfg.NORMALIZE,
        scale_aug=cfg.SCALE_AUG,
        max_height=cfg.MAX_HEIGHT,
        max_width=cfg.MAX_WIDTH,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )
    model = MODELS[cfg.MODEL](vocab_size=len(vocab), pad_idx=vocab.pad_idx).to(device)
    train_loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, label_smoothing=cfg.LABEL_SMOOTHING)
    # Validation never uses label smoothing, so the no_label_smoothing variant can be compared with the others
    valid_loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE, min_lr=cfg.MIN_LR
    )

    row = {"variant": variant, "seed": seed, "status": "ok", "epochs_run": 0}
    best = None
    start = time.perf_counter()
    try:
        for epoch in range(1, args.epochs + 1):
            epoch_lr = optimizer.param_groups[0]["lr"]
            train = run_epoch(model, loaders["train"], train_loss_fn, device, optimizer)
            edits = EditDistanceCounter(vocab)
            valid = run_epoch(model, loaders["valid"], valid_loss_fn, device, on_decode=edits)
            scheduler.step(valid["loss"])
            valid.update(edits.metrics())
            row["epochs_run"] = epoch

            append_row(epochs_path, EPOCH_COLUMNS, {
                "variant": variant, "seed": seed, "epoch": epoch, "current_lr": epoch_lr,
                "train_loss": round(train["loss"], 4), "valid_loss": round(valid["loss"], 4),
                "token_acc": round(valid["token_acc"], 4), "exp_rate": round(valid["exp_rate"], 4),
                "exp_rate_le1": round(valid["exp_rate_le1"], 4), "exp_rate_le2": round(valid["exp_rate_le2"], 4),
                "token_error_rate": round(valid["token_error_rate"], 4),
                "train_time_s": round(train["time"]), "valid_time_s": round(valid["time"]),
            })
            print(
                f"  epoch {epoch:2d} | train loss {train['loss']:.3f} | valid loss {valid['loss']:.3f} "
                f"| exp rate {valid['exp_rate']:.3f} | token error {valid['token_error_rate']:.3f}",
                flush=True,
            )
            if not math.isfinite(valid["loss"]):
                row["status"] = "diverged"
                break
            if best is None or valid["loss"] < best["loss"]:
                best = {**valid, "epoch": epoch}
    except torch.cuda.OutOfMemoryError:
        row["status"] = "out of memory"
        print("  out of memory, skipping this run", flush=True)
    finally:
        row["time_s"] = round(time.perf_counter() - start)
        del model, optimizer, scheduler, loaders
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if best and row["status"] == "ok":
        row.update(
            best_epoch=best["epoch"], valid_loss=round(best["loss"], 4), token_acc=round(best["token_acc"], 4),
            exp_rate=round(best["exp_rate"], 4), exp_rate_le1=round(best["exp_rate_le1"], 4),
            exp_rate_le2=round(best["exp_rate_le2"], 4), token_error_rate=round(best["token_error_rate"], 4),
        )
    return row


"""
------------------------------------------------------------------------
SUMMARY
------------------------------------------------------------------------
"""

def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def summarize(runs_path, summary_path):
    runs = [r for r in read_rows(runs_path, RUN_COLUMNS) if r["status"] == "ok"]
    by_variant = {}
    for r in runs:
        by_variant.setdefault(r["variant"], []).append(r)
    if "baseline" not in by_variant:
        print("\nNo finished baseline run yet, so there is nothing to compare against.")
        return

    def values(variant, key):
        return [float(r[key]) for r in by_variant[variant]]

    base = values("baseline", "valid_loss")
    base_mean = statistics.mean(base)
    table = []
    for variant in VARIANTS:
        if variant not in by_variant:
            continue
        loss = values(variant, "valid_loss")
        mean_loss, std_loss = mean_std(loss)
        # The seed-to-seed spread is the noise. A change only counts when the two sets of runs don't overlap.
        if variant == "baseline":
            verdict = "-"
        elif min(loss) > max(base):
            verdict = "worse"
        elif max(loss) < min(base):
            verdict = "better"
        else:
            verdict = "within noise"
        table.append({
            "variant": variant, "runs": len(loss), "valid_loss": mean_loss, "valid_loss_std": std_loss,
            "change_vs_baseline": mean_loss - base_mean,
            "exp_rate": statistics.mean(values(variant, "exp_rate")),
            "exp_rate_le1": statistics.mean(values(variant, "exp_rate_le1")),
            "token_error_rate": statistics.mean(values(variant, "token_error_rate")),
            "verdict": verdict,
        })

    print("\n" + "=" * 104)
    print(f"{'variant':24s} {'runs':>4} {'valid loss':>17} {'vs baseline':>11} {'exp rate':>8} {'<=1 wrong':>9} "
          f"{'token err':>9}  verdict")
    for t in table:
        print(
            f"{t['variant']:24s} {t['runs']:>4} {t['valid_loss']:>9.4f} +/- {t['valid_loss_std']:.4f} "
            f"{t['change_vs_baseline']:>+11.4f} {t['exp_rate']:>8.3f} {t['exp_rate_le1']:>9.3f} "
            f"{t['token_error_rate']:>9.3f}  {t['verdict']}"
        )
    print("Lower valid loss is better. 'better' / 'worse' means the variant's runs and the baseline's runs don't overlap.")
    if any(t["runs"] < 3 for t in table):
        print("With fewer than 3 seeds the spread is a rough guide: treat close calls as 'within noise'.")
    write_rows(summary_path, list(table[0]), [{k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()} for t in table])
    print(f"Summary saved to {summary_path}")


"""
------------------------------------------------------------------------
MAIN
------------------------------------------------------------------------
"""

def parse_args():
    parser = argparse.ArgumentParser(description="Ablation study of the hybrid model on the mini dataset.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43], help="seeds to repeat every variant with")
    parser.add_argument("--epochs", type=int, default=10, help="epochs per run (default: %(default)s)")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS),
                        help="only run these (baseline is always included)")
    parser.add_argument("--out-dir", default="./results", help="where the csv files go")
    parser.add_argument("--list", action="store_true", help="print the variants and exit")
    parser.add_argument("--report", action="store_true", help="only print the summary of finished runs")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list:
        for name, overrides in VARIANTS.items():
            print(f"{name:24s} {overrides or 'tuned config as is'}")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs_path = out_dir / "ablation_epochs.csv"
    runs_path = out_dir / "ablation_runs.csv"
    summary_path = out_dir / "ablation_summary.csv"

    if not args.report:
        device = cfg.get_device()
        print(f"Device: {device} | {len(args.variants)} variants x {len(args.seeds)} seeds x {args.epochs} epochs")
        if device.type != "cuda":
            print("WARNING: not running on a GPU, so this will take far too long. Use the project's .venv python.")
        selected = [v for v in VARIANTS if v in args.variants or v == "baseline"]
        done = {(r["variant"], r["seed"]) for r in read_rows(runs_path, RUN_COLUMNS)}

        for seed in args.seeds:
            for variant in selected:
                if (variant, str(seed)) in done:
                    continue
                print(f"\n===== {variant} | seed {seed} | {VARIANTS[variant] or 'tuned config as is'} =====", flush=True)
                row = run_one(variant, seed, args, device, epochs_path)
                append_row(runs_path, RUN_COLUMNS, row)  # a crash keeps every finished run

    summarize(runs_path, summary_path)


if __name__ == "__main__":
    main()
