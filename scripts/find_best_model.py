"""Random hyperparameter search; prints the best settings found: python -m scripts.find_best_model

Each trial trains the chosen model for a few epochs with one sampled set of hyperparameters and is scored by its
lowest validation loss. Trial 0 is always the current configs/config.py, so you can see whether anything beat it.
Every finished trial is appended to a log, so an interrupted search resumes where it stopped, and a larger
--trials continues the same sequence. Use --trials 0 to just re-print the summary of a log.
"""
import argparse
import csv
import gc
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

from configs import config as cfg
from scripts.train import MODELS, run_epoch
from src.data.dataset import build_dataloaders

"""
------------------------------------------------------------------------
SEARCH SPACE: edit this to change what is tuned. Each value is a config.py name.
("log", lo, hi) = log-uniform, ("uniform", lo, hi) = uniform, ("choice", [..]) = one of a list
------------------------------------------------------------------------
"""
SPACE = {
    "LR": ("log", 3e-5, 1e-3),
    "WEIGHT_DECAY": ("log", 1e-5, 1e-2),
    "LABEL_SMOOTHING": ("uniform", 0.0, 0.2),
    "ENC_DROPOUT": ("uniform", 0.1, 0.3),
    "DEC_DROPOUT": ("uniform", 0.0, 0.3),
    "BATCH_SIZE": ("choice", [6, 8, 12]),
}

# config.py values as loaded; trials overwrite cfg, so these must be captured before any trial runs
BASELINE = {name: getattr(cfg, name) for name in SPACE}

PRUNE_MIN_EPOCH = 3   # earliest epoch a trial can be stopped early
PRUNE_MIN_TRIALS = 3  # finished trials needed before there is a median to compare against


def sample(rng):
    params = {}
    for name, (kind, *spec) in SPACE.items():
        if kind == "log":
            value = float(f"{math.exp(rng.uniform(math.log(spec[0]), math.log(spec[1]))):.2g}")
        elif kind == "uniform":
            value = round(rng.uniform(*spec), 2)
        else:
            value = rng.choice(spec[0])
        params[name] = value
    return params


def make_trials(n, seed):
    """Trial 0 is the current config; the rest are drawn in a fixed order, so more trials extend the same list."""
    rng = random.Random(seed)
    trials = [dict(BASELINE)]
    trials += [sample(rng) for _ in range(n - 1)]
    return trials[:n]


"""
------------------------------------------------------------------------
PER-EPOCH CSV: one row per epoch of every trial, for all models in one file
------------------------------------------------------------------------
"""
CSV_COLUMNS = [
    "model", "data", "epochs", "trial", "epoch", *SPACE,
    "current_lr", "train_loss", "valid_loss", "token_acc", "exp_rate", "train_time_s", "valid_time_s",
]
CSV_KEY = ("model", "data", "epochs", "trial")  # identifies one trial; "epochs" is the planned epochs per trial


def read_epoch_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CSV_COLUMNS:
            sys.exit(f"{path} has different columns than this script writes (was SPACE changed?). Move or delete it.")
        return list(reader)


def clear_trial_rows(path, key):
    """Drop rows left by an interrupted run of this trial, so rerunning it doesn't leave duplicates."""
    rows = read_epoch_rows(path)
    kept = [r for r in rows if tuple(r[k] for k in CSV_KEY) != key]
    if len(kept) != len(rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(kept)


def append_epoch_row(path, row):
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, CSV_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


"""
------------------------------------------------------------------------
ONE TRIAL
------------------------------------------------------------------------
"""

def run_trial(model_name, trial, params, args, device, peers, csv_path):
    """Train one config. peers are the finished trials, used to stop this one early if it is clearly behind."""
    data = "full" if args.full else "mini"
    clear_trial_rows(csv_path, (model_name, data, str(args.epochs), str(trial)))
    for name, value in params.items():
        setattr(cfg, name, value)  # the models read their dropout etc. from cfg when they are built
    cfg.seed_everything(cfg.SEED)

    loaders, vocab = build_dataloaders(
        cfg.DATA_DIR,
        batch_size=cfg.BATCH_SIZE,
        normalize=cfg.NORMALIZE,
        scale_aug=cfg.SCALE_AUG,
        max_height=cfg.MAX_HEIGHT,
        max_width=cfg.MAX_WIDTH,
        num_workers=8,
    )
    model = MODELS[model_name](vocab_size=len(vocab), pad_idx=vocab.pad_idx).to(device)
    train_loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, label_smoothing=cfg.LABEL_SMOOTHING)
    # Validation never uses label smoothing, otherwise trials with different smoothing couldn't be compared
    valid_loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE, min_lr=cfg.MIN_LR
    )

    result = {"valid_losses": [], "best_valid_loss": float("inf"), "pruned": False, "failed": None}
    start = time.perf_counter()
    try:
        for epoch in range(1, args.epochs + 1):
            epoch_lr = optimizer.param_groups[0]["lr"]
            train = run_epoch(model, loaders["train"], train_loss_fn, device, optimizer)
            valid = run_epoch(model, loaders["valid"], valid_loss_fn, device)
            scheduler.step(valid["loss"])
            # Written right away, so progress is visible while a trial runs and survives a crash.
            # train_loss includes label smoothing, valid_loss doesn't, so the two aren't directly comparable.
            append_epoch_row(csv_path, {
                "model": model_name, "data": data, "epochs": args.epochs, "trial": trial, "epoch": epoch,
                **params,
                "current_lr": epoch_lr,
                "train_loss": round(train["loss"], 4),
                "valid_loss": round(valid["loss"], 4),
                "token_acc": round(valid["token_acc"], 4),
                "exp_rate": round(valid["exp_rate"], 4),
                "train_time_s": round(train["time"]),
                "valid_time_s": round(valid["time"]),
            })
            result["valid_losses"].append(valid["loss"])
            print(
                f"  epoch {epoch:2d} | train loss {train['loss']:.3f} | valid loss {valid['loss']:.3f} | token acc {valid['token_acc']:.3f} "
                f"| exp rate {valid['exp_rate']:.3f}",
                flush=True,
            )

            if not math.isfinite(valid["loss"]):
                result["failed"] = "loss diverged"
                break
            if valid["loss"] < result["best_valid_loss"]:
                result.update(
                    best_valid_loss=valid["loss"],
                    best_epoch=epoch,
                    token_acc=valid["token_acc"],
                    exp_rate=valid["exp_rate"],
                )

            # Median rule: stop a trial that is worse than half of the finished ones at the same epoch
            same_epoch = [p["valid_losses"][epoch - 1] for p in peers if len(p["valid_losses"]) >= epoch]
            if (
                args.prune
                and epoch >= PRUNE_MIN_EPOCH
                and epoch < args.epochs
                and len(same_epoch) >= PRUNE_MIN_TRIALS
                and valid["loss"] > statistics.median(same_epoch)
            ):
                result["pruned"] = True
                print("  stopped early: behind the median of finished trials", flush=True)
                break
    except torch.cuda.OutOfMemoryError:
        result["failed"] = "out of memory"
        print("  out of memory, skipping this trial", flush=True)
    finally:
        result["time_s"] = round(time.perf_counter() - start)
        del model, optimizer, scheduler, loaders
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result


"""
------------------------------------------------------------------------
LOG AND SUMMARY
------------------------------------------------------------------------
"""

def load_log(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(records, out_dir, tag):
    """Print every trial ranked by validation loss and write the best settings to a json file; returns the best."""
    ok = [r for r in records if not r["failed"] and math.isfinite(r["best_valid_loss"])]
    if not ok:
        print("\nNo trial finished successfully, so there is no best config.")
        return None
    ok.sort(key=lambda r: r["best_valid_loss"])
    names = list(SPACE)

    print("\n" + "=" * 100)
    print(f"{'rank':>4} {'trial':>5} {'valid loss':>10} {'exp rate':>8} {'epoch':>5}  " + "  ".join(names))
    for rank, r in enumerate(ok, 1):
        tag_text = " (stopped early)" if r["pruned"] else ""
        print(
            f"{rank:>4} {r['trial']:>5} {r['best_valid_loss']:>10.4f} {r['exp_rate']:>8.3f} {r['best_epoch']:>5}  "
            + "  ".join(str(r["params"][n]) for n in names)
            + tag_text
        )

    # A trial stopped early only has a loss for the epochs it ran, so it can't win
    finished = [r for r in ok if not r["pruned"]]
    best = (finished or ok)[0]
    baseline = next((r for r in ok if r["trial"] == 0), None)
    print("\nBest parameters (trial %d, valid loss %.4f, exp rate %.3f at epoch %d):"
          % (best["trial"], best["best_valid_loss"], best["exp_rate"], best["best_epoch"]))
    for name, value in best["params"].items():
        print(f"  {name} = {value}")
    if baseline and best["trial"] != 0:
        print(f"\nCurrent config.py scored {baseline['best_valid_loss']:.4f}, "
              f"an improvement of {baseline['best_valid_loss'] - best['best_valid_loss']:.4f}.")
    elif baseline:
        print("\nNothing beat the current config.py.")

    best_path = out_dir / f"best_params_{tag}.json"
    best_path.write_text(json.dumps(best["params"], indent=2))
    print(f"\nSaved to {best_path}. Paste the values into configs/config.py to use them.")
    print(f"The best epoch count was {best['best_epoch']} of {len(best['valid_losses'])}: "
          "when you train longer, rely on early stopping rather than this number.")
    return best


"""
------------------------------------------------------------------------
MAIN
------------------------------------------------------------------------
"""

def parse_args():
    parser = argparse.ArgumentParser(description="Random search over the hyperparameters in SPACE.")
    parser.add_argument(
        "--model", nargs="+", choices=[*MODELS, "all"], default=["all"],
        help="model(s) to tune, one after another, e.g. --model densenet hybrid (default: all)",
    )
    parser.add_argument(
        "--full", action=argparse.BooleanOptionalAction, default=False,
        help="tune on the full dataset instead of the mini one (much slower)",
    )
    parser.add_argument("--epochs", type=int, default=10, help="epochs per trial (default: %(default)s)")
    parser.add_argument("--trials", type=int, default=12, help="total trials including the baseline; 0 only reports")
    parser.add_argument("--seed", type=int, default=0, help="seed for sampling the configs (default: %(default)s)")
    parser.add_argument("--out-dir", default="./results", help="where the logs, epoch csv and best params go")
    parser.add_argument(
        "--prune", action=argparse.BooleanOptionalAction, default=True,
        help="stop trials that fall behind the median early. Early epochs favor high learning rates, "
             "so use --no-prune for a fairer but slower search",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    models = list(MODELS) if "all" in args.model else list(dict.fromkeys(args.model))
    cfg.FULL = args.full
    cfg.DATA_DIR = cfg.FULL_DATA_DIR if args.full else cfg.DATA_DIR
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "hparam_search_epochs.csv"  # shared by all models
    device = cfg.get_device()
    print(f"Device: {device} | models: {', '.join(models)} | epoch log: {csv_path}")

    best_per_model = {}
    for model_name in models:
        cfg.MODEL = model_name
        tag = f"{model_name}_{'full' if args.full else 'mini'}_e{args.epochs}"
        log_path = out_dir / f"hparam_search_{tag}.jsonl"
        records = load_log(log_path)
        done = {r["trial"] for r in records}
        print(f"\n########## {tag} | {len(done)} trials already logged ##########")

        for i, params in enumerate(make_trials(args.trials, args.seed)):
            if i in done:
                continue
            print(f"\n===== {model_name} trial {i}/{args.trials - 1}: {params} =====", flush=True)
            peers = [r for r in records if not r["failed"]]
            result = run_trial(model_name, i, params, args, device, peers, csv_path)
            record = {"trial": i, "params": params, **result}
            records.append(record)
            with log_path.open("a") as f:  # appended as it finishes, so a crash keeps earlier trials
                f.write(json.dumps(record) + "\n")

        best_per_model[model_name] = summarize(records, out_dir, tag)

    if len(models) > 1:
        print("\n" + "=" * 100 + "\nBest valid loss per model:")
        for name, best in best_per_model.items():
            if best:
                print(f"  {name:10s} {best['best_valid_loss']:.4f} (exp rate {best['exp_rate']:.3f}, trial {best['trial']})")


if __name__ == "__main__":
    main()
