import json
import random
import re
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# A few full-dataset renders exceed PIL's decompression-bomb limit. They're our own parser's output and get
# downscaled anyway, so turn the check off. Set at module level so DataLoader workers get it too.
Image.MAX_IMAGE_PIXELS = None

"""
------------------------------------------------------------------------
TOKENIZER + VOCAB
------------------------------------------------------------------------
"""

# Padding, beginning-of-sequence, end-of-sequence, unknown tokens
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"

# LaTeX commands (\frac), escaped symbols (\{, \\, \,), or any single non-space char
TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\.|\S")


def tokenize(latex: str):
    return TOKEN_RE.findall(latex)


class Vocab:
    def __init__(self, tokens):
        self.itos = [PAD, BOS, EOS, UNK] + sorted(set(tokens) - {PAD, BOS, EOS, UNK})   # index to string
        self.stoi = {t: i for i, t in enumerate(self.itos)}                             # string to index

    @property
    def pad_idx(self):
        return self.stoi[PAD]

    @property
    def bos_idx(self):
        return self.stoi[BOS]

    @property
    def eos_idx(self):
        return self.stoi[EOS]

    def __len__(self):
        return len(self.itos)

    def encode(self, latex: str):
        unk = self.stoi[UNK]
        return [self.stoi.get(t, unk) for t in tokenize(latex)]

    def decode(self, ids):
        specials = {self.pad_idx, self.bos_idx, self.eos_idx}
        return " ".join(self.itos[i] for i in ids if i not in specials)

    @classmethod
    def from_dir(cls, label_dir: Path):
        tokens = []
        for txt_path in sorted(Path(label_dir).glob("*.txt")):
            tokens.extend(tokenize(txt_path.read_text(encoding="utf-8")))
        return cls(tokens)

    def save(self, path: Path):
        Path(path).write_text("\n".join(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        vocab = cls([])
        vocab.itos = Path(path).read_text(encoding="utf-8").split("\n")
        vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
        return vocab


"""
------------------------------------------------------------------------
DATASET
------------------------------------------------------------------------
"""

def image_to_tensor(img: Image.Image, max_height, max_width, ratio=1.0, mean=None, std=None):
    """Grayscale PIL image -> (1, H, W) float tensor, in the form the model trains on. Shared with predict.py."""
    # Without augmentation, only downscale oversized images; upscaling would undo the parser's consistent stroke scale
    ratio = min(ratio, max_height / img.height, max_width / img.width)
    if ratio != 1.0:
        new_size = (
            max(1, round(img.width * ratio)),
            max(1, round(img.height * ratio)),
        )
        img = img.resize(new_size, Image.LANCZOS)

    # Invert to white strokes on black (padding value 0 = background), scale to [0, 1]
    x = 1.0 - torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    if mean is not None and std is not None:
        x = (x - mean) / std
    return x.unsqueeze(0)  # (1, H, W)


class MathWritingDataset(Dataset):
    """Pairs of <stem>.png / <stem>.txt in one split directory (e.g. mini_mathwriting/train)."""

    def __init__(
        self,
        split_dir: Path,
        vocab: Vocab,
        max_height=256,
        max_width=1024,
        mean=None,
        std=None,
        scale_aug=None,
    ):
        self.png_paths = sorted(Path(split_dir).glob("*.png"))
        self.vocab = vocab
        self.max_height = max_height
        self.max_width = max_width
        self.mean = mean
        self.std = std
        self.scale_aug = scale_aug  # (lo, hi) random resize factor, or None to disable

    def __len__(self):
        return len(self.png_paths)

    def __getitem__(self, idx):
        png_path = self.png_paths[idx]
        img = Image.open(png_path).convert("L")

        # Random rescale (CoMER-style) so the model sees varied stroke sizes; train split only
        ratio = random.uniform(*self.scale_aug) if self.scale_aug else 1.0
        x = image_to_tensor(img, self.max_height, self.max_width, ratio, self.mean, self.std)

        latex = png_path.with_suffix(".txt").read_text(encoding="utf-8")
        ids = [self.vocab.bos_idx] + self.vocab.encode(latex) + [self.vocab.eos_idx]
        return x, torch.tensor(ids, dtype=torch.long)


def compute_mean_std(dataset: MathWritingDataset):
    """Pixel mean/std over a dataset (run on train only, before setting mean/std on it)."""
    total, total_sq, count = 0.0, 0.0, 0
    for x, _ in dataset:
        total += x.sum().item()
        total_sq += (x**2).sum().item()
        count += x.numel()
    mean = total / count
    return mean, (total_sq / count - mean**2) ** 0.5


def cached_mean_std(dataset: MathWritingDataset, cache_path: Path):
    """compute_mean_std, saved to disk and redone only if the images or size limits change."""
    key = {
        "num_images": len(dataset),
        "num_bytes": sum(p.stat().st_size for p in dataset.png_paths),
        "max_height": dataset.max_height,
        "max_width": dataset.max_width,
    }
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache["key"] == key:
            return cache["mean"], cache["std"]

    print("Computing train mean/std (saved for later runs)...")
    mean, std = compute_mean_std(dataset)
    cache_path.write_text(json.dumps({"key": key, "mean": mean, "std": std}), encoding="utf-8")
    return mean, std


"""
------------------------------------------------------------------------
BATCHING
------------------------------------------------------------------------
"""

def collate(batch, pad_idx: int, pad_value: float = 0.0):
    """Pad images to the largest H/W in the batch and labels to the longest sequence.

    Returns:
        images: (B, 1, H, W)
        image_mask: (B, H, W), True where pixels are padding
        labels: (B, L), padded with pad_idx
    """
    images, labels = zip(*batch)
    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)

    padded = torch.full((len(images), 1, max_h, max_w), pad_value)
    mask = torch.ones((len(images), max_h, max_w), dtype=torch.bool)
    for i, img in enumerate(images):
        _, h, w = img.shape
        padded[i, :, :h, :w] = img
        mask[i, :h, :w] = False

    labels = torch.nn.utils.rnn.pad_sequence(
        labels, batch_first=True, padding_value=pad_idx
    )
    return padded, mask, labels


def make_collate_fn(pad_idx: int, pad_value: float = 0.0):
    # partial of a module-level function, not a closure, so DataLoader workers can pickle it (macOS uses spawn)
    return partial(collate, pad_idx=pad_idx, pad_value=pad_value)


"""
------------------------------------------------------------------------
DATALOADERS
------------------------------------------------------------------------
"""

def build_dataloaders(data_root: Path, batch_size=8, num_workers=4, normalize=False, scale_aug=None, pin_memory=True, **dataset_kwargs):
    data_root = Path(data_root)
    vocab = Vocab.from_dir(data_root / "train")

    pad_value = 0.0
    if normalize:
        mean, std = cached_mean_std(
            MathWritingDataset(data_root / "train", vocab, **dataset_kwargs),
            data_root / "mean_std.json",
        )
        dataset_kwargs.update(mean=mean, std=std)
        pad_value = -mean / std  # background (0) after normalization

    collate = make_collate_fn(vocab.pad_idx, pad_value)
    loaders = {}
    for split in ["train", "valid", "test"]:
        aug = scale_aug if split == "train" else None
        ds = MathWritingDataset(data_root / split, vocab, scale_aug=aug, **dataset_kwargs)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            persistent_workers=num_workers > 0,  # restarting workers every epoch is slow on Windows/macOS
            pin_memory=pin_memory,
            collate_fn=collate,
        )
    return loaders, vocab
