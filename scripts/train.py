import argparse
import csv
import sys
import time
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from configs import config as cfg
from src.data.dataset import build_dataloaders
from src.model.densenet import DenseNetTransformer
from src.model.hybrid import HybridCNNTransformer

MODELS = {"densenet": DenseNetTransformer, "hybrid": HybridCNNTransformer}

"""
------------------------------------------------------------------------
TRAINING LOOP
------------------------------------------------------------------------
"""

def run_epoch(model, loader, loss_fn, device, optimizer=None, clip=cfg.GRAD_CLIP, on_decode=None):
    """One pass over loader; trains if optimizer is given, otherwise evaluates.

    on_decode(preds, labels), if given, is called with each evaluated batch's greedy predictions and true labels."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens, correct_tokens, correct_seqs, num_seqs = 0.0, 0, 0, 0, 0
    # Mixed precision on CUDA GPUs that support it; bfloat16 needs no gradient scaler
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = partial(torch.autocast, "cuda", dtype=torch.bfloat16, enabled=use_amp)
    data_time, decode_time = 0.0, 0.0
    start = batch_end = time.perf_counter()

    with torch.set_grad_enabled(training):
        for images, image_mask, labels in tqdm(loader, leave=False):
            data_time += time.perf_counter() - batch_end  # time spent waiting on the DataLoader
            images, image_mask, labels = images.to(device), image_mask.to(device), labels.to(device)
            # Teacher forcing: feed <bos> y1 ... yn, predict y1 ... yn <eos>
            tgt_in, tgt_out = labels[:, :-1], labels[:, 1:]

            with autocast():
                logits = model(images, image_mask, tgt_in)  # (B, L, vocab)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()

            not_pad = tgt_out != loss_fn.ignore_index
            hits = (logits.argmax(-1) == tgt_out) & not_pad
            n = not_pad.sum().item()
            total_loss += loss.item() * n
            total_tokens += n
            correct_tokens += hits.sum().item()
            num_seqs += labels.size(0)

            if not training:
                # Free-running: the model reads back its own tokens, so one early mistake carries through.
                decode_start = time.perf_counter()
                with autocast():
                    preds = model.greedy_decode(images, image_mask, max_len=labels.size(1) - 1)
                decode_time += time.perf_counter() - decode_start
                if on_decode is not None:
                    on_decode(preds, labels)
                width = max(preds.size(1), labels.size(1))
                preds = F.pad(preds, (0, width - preds.size(1)), value=loss_fn.ignore_index)
                padded_labels = F.pad(labels, (0, width - labels.size(1)), value=loss_fn.ignore_index)
                correct_seqs += (preds == padded_labels).all(1).sum().item()

            batch_end = time.perf_counter()

    metrics = {"loss": total_loss / total_tokens, "token_acc": correct_tokens / total_tokens}
    metrics["time"], metrics["data_time"] = time.perf_counter() - start, data_time
    if not training:
        metrics["exp_rate"] = correct_seqs / num_seqs
        metrics["decode_time"] = decode_time
    return metrics


"""
------------------------------------------------------------------------
CHECKPOINTING
------------------------------------------------------------------------
"""

def save_checkpoint(path: Path, model, optimizer, scheduler, epoch, best, train_ds, valid_metrics):
    # mean/std are saved so predict.py can normalize new images the same way
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),  # AdamW moment estimates, needed to resume training
            "scheduler": scheduler.state_dict(),  # plateau counter and best loss seen by the LR scheduler
            "epoch": epoch,
            "best": best,  # lowest valid loss so far, so resuming doesn't overwrite a better best.pt
            "config": {k: v for k, v in vars(cfg).items() if k.isupper()},  # settings used for this run
            "mean": train_ds.mean,
            "std": train_ds.std,
            "valid": valid_metrics,
        },
        path,
    )


# Per-epoch metrics written to OUT_DIR/<model>/history.csv, for plotting training curves
HISTORY_FIELDS = ["epoch", "lr", "train_loss", "train_token_acc", "valid_loss", "valid_token_acc", "valid_exp_rate"]


def start_history(path: Path, start_epoch: int):
    """New run: write a fresh header. Resume: drop rows past the last finished epoch so none repeat."""
    rows = []
    if start_epoch > 1 and path.exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["epoch"]) < start_epoch]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def append_history(path: Path, epoch, lr, train_m, valid_m):
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, HISTORY_FIELDS).writerow({
            "epoch": epoch, "lr": lr,
            "train_loss": train_m["loss"], "train_token_acc": train_m["token_acc"],
            "valid_loss": valid_m["loss"], "valid_token_acc": valid_m["token_acc"],
            "valid_exp_rate": valid_m["exp_rate"],
        })


# Settings that may change between a run and its resume; any other difference aborts the resume
RESUMABLE_KEYS = {"EPOCHS", "RESUME", "OUT_DIR", "NUM_WORKERS"}


def check_resume_config(saved: dict):
    """Exit if the current config differs from the checkpoint's in anything outside RESUMABLE_KEYS."""
    current = {k: v for k, v in vars(cfg).items() if k.isupper()}
    # Keys only one side has (e.g. a setting added to config.py after the checkpoint) can't be compared
    diffs = [
        f"  {k}: checkpoint {saved[k]!r} -> now {current[k]!r}"
        for k in sorted(saved.keys() & current.keys() - RESUMABLE_KEYS)
        if saved[k] != current[k]
    ]
    if diffs:
        sys.exit("Config differs from the checkpoint being resumed:\n" + "\n".join(diffs)
                 + "\nRestore these settings, or set RESUME = False to start a new run.")


def load_checkpoint(path: Path, model, optimizer, scheduler, device):
    """Restore training state in place; returns (last finished epoch, best valid loss)."""
    ckpt = torch.load(path, map_location=device)
    check_resume_config(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["best"]


"""
------------------------------------------------------------------------
MAIN
------------------------------------------------------------------------
"""

def parse_args():
    parser = argparse.ArgumentParser(description="Train a model; other settings come from configs/config.py.")
    parser.add_argument(
        "--model", choices=MODELS, default=cfg.MODEL, help="model to train (default: %(default)s, from config.py)"
    )
    parser.add_argument(
        "--full", action=argparse.BooleanOptionalAction, default=cfg.FULL, help="train on the full dataset"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    # Written back to cfg so checkpoints record what was actually used
    cfg.MODEL, cfg.FULL = args.model, args.full
    if cfg.FULL:
        cfg.DATA_DIR = cfg.FULL_DATA_DIR
    # One folder per model and dataset, so runs don't overwrite each other
    out_dir = Path(cfg.OUT_DIR) / (f"{cfg.MODEL}_full" if cfg.FULL else cfg.MODEL)
    last_path = out_dir / "last.pt"
    
    # Bail before anything is written to out_dir if resume is requested but last.pt doesn't exist
    if cfg.RESUME and not last_path.exists():
        sys.exit(f"RESUME is on but {last_path} doesn't exist.")

    cfg.seed_everything(cfg.SEED)
    device = cfg.get_device()
    print("Device:", device)

    loaders, vocab = build_dataloaders(
        cfg.DATA_DIR,
        batch_size=cfg.BATCH_SIZE,
        normalize=cfg.NORMALIZE,
        scale_aug=cfg.SCALE_AUG,
        max_height=cfg.MAX_HEIGHT,
        max_width=cfg.MAX_WIDTH,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    train_ds = loaders["train"].dataset
    print(f"Vocab {len(vocab)} | train {len(train_ds)} | valid {len(loaders['valid'].dataset)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(out_dir / "vocab.txt")

    print("Model:", cfg.MODEL)
    model = MODELS[cfg.MODEL](vocab_size=len(vocab), pad_idx=vocab.pad_idx).to(device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, label_smoothing=cfg.LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE, min_lr=cfg.MIN_LR
    )

    start_epoch, best = 1, float("inf")
    if cfg.RESUME:
        done, best = load_checkpoint(last_path, model, optimizer, scheduler, device)
        start_epoch = done + 1
        print(f"Resumed from epoch {done} (best valid loss {best:.3f})")
    history_path = out_dir / "history.csv"
    start_history(history_path, start_epoch)

    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        train_m = run_epoch(model, loaders["train"], loss_fn, device, optimizer)
        valid_m = run_epoch(model, loaders["valid"], loss_fn, device)
        scheduler.step(valid_m["loss"])
        print(
            f"epoch {epoch:3d} | lr {optimizer.param_groups[0]['lr']:.1e} "
            f"| train loss {train_m['loss']:.3f} | valid loss {valid_m['loss']:.3f} "
            f"| token acc {valid_m['token_acc']:.3f} | exp rate {valid_m['exp_rate']:.3f}"
        )
        print(
            f"  time: train {train_m['time']:.0f}s (waiting on data {train_m['data_time']:.0f}s) "
            f"| valid {valid_m['time']:.0f}s (waiting on data {valid_m['data_time']:.0f}s, "
            f"greedy decode {valid_m['decode_time']:.0f}s)"
        )

        if valid_m["loss"] < best:
            best = valid_m["loss"]
            save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, epoch, best, train_ds, valid_m)
            print(f"  saved best.pt (valid loss {best:.3f})")

        # Every epoch, so a crash loses at most one epoch
        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best, train_ds, valid_m)
        append_history(history_path, epoch, optimizer.param_groups[0]["lr"], train_m, valid_m)


if __name__ == "__main__":
    main()
