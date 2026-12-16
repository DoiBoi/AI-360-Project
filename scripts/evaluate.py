"""Run a trained model over the test split: python -m scripts.evaluate --model hybrid --full"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from configs import config as cfg
from scripts.train import MODELS, run_epoch
from src.data.dataset import MathWritingDataset, Vocab, make_collate_fn

# Settings that decide the model's shape. Restored from the checkpoint, so it still loads after the config changes.
MODEL_KEYS = [
    "D_MODEL", "GROWTH_RATE", "DENSE_LAYERS", "REDUCTION", "ENC_DROPOUT", "ENC_HEADS",
    "ENC_LAYERS", "DEC_HEADS", "DEC_LAYERS", "DEC_DROPOUT", "MAX_LEN",
]


def load_run(out_dir: Path, model_name: str, checkpoint: str, device):
    """Load a trained model, its vocab and its checkpoint (which holds the mean/std it was trained with)."""
    ckpt = torch.load(Path(out_dir) / f"{checkpoint}.pt", map_location=device)
    for key in MODEL_KEYS:
        if key in ckpt["config"]:
            setattr(cfg, key, ckpt["config"][key])

    # The vocab saved at training time, so token ids match what the model learned
    vocab = Vocab.load(Path(out_dir) / "vocab.txt")
    model = MODELS[model_name](vocab_size=len(vocab), pad_idx=vocab.pad_idx).to(device)
    model.load_state_dict(ckpt["model"])
    return model, vocab, ckpt


def build_split_loader(split_dir: Path, vocab: Vocab, ckpt, batch_size=cfg.BATCH_SIZE, num_workers=4):
    """Images are sized and normalized with the settings the model was trained with. No shuffling or augmentation."""
    settings, mean, std = ckpt["config"], ckpt["mean"], ckpt["std"]
    dataset = MathWritingDataset(
        split_dir, vocab, max_height=settings["MAX_HEIGHT"], max_width=settings["MAX_WIDTH"], mean=mean, std=std
    )
    pad_value = 0.0 if mean is None else -mean / std  # background (0) after normalization
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=make_collate_fn(vocab.pad_idx, pad_value),
    )


@torch.no_grad()
def show_examples(model, loader, vocab, device, count):
    """Print the first `count` images' true LaTeX next to what the model read."""
    model.eval()
    images, image_mask, labels = next(iter(loader))
    images, image_mask = images[:count].to(device), image_mask[:count].to(device)
    preds = model.greedy_decode(images, image_mask, max_len=cfg.MAX_LEN - 1).cpu()
    for truth, pred in zip(labels[:count].tolist(), preds.tolist()):
        truth, pred = vocab.decode(truth), vocab.decode(pred)
        print(f"  [{'ok' if truth == pred else 'x '}] true: {truth}\n         pred: {pred}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained model; other settings come from the checkpoint.")
    parser.add_argument("--model", choices=MODELS, default=cfg.MODEL, help="model to evaluate (default: %(default)s)")
    parser.add_argument(
        "--full", action=argparse.BooleanOptionalAction, default=cfg.FULL, help="the model trained on the full dataset"
    )
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best", help="which saved model to use")
    parser.add_argument("--split", choices=["test", "valid"], default="test", help="which split to run through")
    parser.add_argument("--data-dir", help="folder with the train/valid/test splits (default: from config.py)")
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=4, help="data loading processes")
    parser.add_argument("--examples", type=int, default=0, help="also print this many predictions next to the truth")
    return parser.parse_args()


def main():
    args = parse_args()
    run_name = f"{args.model}_full" if args.full else args.model
    out_dir = Path(cfg.OUT_DIR) / run_name  # same folder naming as train.py
    data_root = Path(args.data_dir or (cfg.FULL_DATA_DIR if args.full else cfg.DATA_DIR))
    device = cfg.get_device()
    print("Device:", device)

    model, vocab, ckpt = load_run(out_dir, args.model, args.checkpoint, device)
    loader = build_split_loader(data_root / args.split, vocab, ckpt, args.batch_size, args.workers)
    num_images = len(loader.dataset)
    print(f"{run_name} {args.checkpoint}.pt (epoch {ckpt['epoch']}) on {args.split}: {num_images} images")

    # Same loss as training, so it can be compared with the valid loss in the training log
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, label_smoothing=cfg.LABEL_SMOOTHING)
    metrics = run_epoch(model, loader, loss_fn, device)

    print(f"  exp rate   {metrics['exp_rate']:.4f}  (whole expression exactly right)")
    print(f"  token acc  {metrics['token_acc']:.4f}  (teacher forced)")
    print(f"  loss       {metrics['loss']:.4f}")
    print(f"  time       {metrics['time']:.0f}s")

    result = {"model": args.model, "full": args.full, "checkpoint": args.checkpoint, "epoch": ckpt["epoch"],
              "split": args.split, "num_images": num_images, **metrics}
    result_path = out_dir / f"{args.split}_{args.checkpoint}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {result_path}")

    if args.examples:
        show_examples(model, loader, vocab, device, args.examples)


if __name__ == "__main__":
    main()
