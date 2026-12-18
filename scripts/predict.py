"""Turn handwriting into LaTeX: python -m scripts.predict --model hybrid --full ink.inkml picture.png"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image

from configs import config as cfg
from scripts.evaluate import load_run
from scripts.train import MODELS
from src.data.dataset import image_to_tensor
from src.data.parser import parse_mathwriting_inkml, render_strokes_to_png


def join_latex(tokens):
    """Join tokens into LaTeX, adding a space only where one is needed: between a \\command and a letter."""
    out, prev = "", ""
    for token in tokens:
        if re.fullmatch(r"\\[a-zA-Z]+", prev) and token[0].isalpha():
            out += " "
        out += token
        prev = token
    return out


def load_image(path: Path, work_dir: Path) -> Image.Image:
    """A grayscale image from a picture, or from an InkML file rendered the way the training images were."""
    if path.suffix.lower() == ".inkml":
        strokes, _ = parse_mathwriting_inkml(path)
        if not strokes:
            raise ValueError(f"{path} has no strokes")
        rendered = work_dir / "ink.png"
        render_strokes_to_png(strokes, rendered)
        path = rendered

    img = Image.open(path)
    if "A" in img.getbands() or img.mode == "P":  # transparent background would turn black, so put it on white
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img.convert("RGBA"))
    return img.convert("L")


@torch.no_grad()
def predict(model, vocab, ckpt, img: Image.Image, device) -> str:
    """Greedy-decode one image into a LaTeX string, sized and normalized like the training images."""
    settings = ckpt["config"]
    x = image_to_tensor(img, settings["MAX_HEIGHT"], settings["MAX_WIDTH"], mean=ckpt["mean"], std=ckpt["std"])
    images = x.unsqueeze(0).to(device)  # (1, 1, H, W)
    image_mask = torch.zeros(1, x.size(1), x.size(2), dtype=torch.bool, device=device)  # no padding
    ids = model.eval().greedy_decode(images, image_mask, max_len=cfg.MAX_LEN - 1)[0].tolist()
    return join_latex(vocab.decode(ids).split())


def parse_args():
    parser = argparse.ArgumentParser(description="Read handwritten math from images or InkML files.")
    parser.add_argument("files", nargs="+", type=Path, help=".inkml files, or images (.png, .jpg) of dark ink on white")
    parser.add_argument("--model", choices=MODELS, default=cfg.MODEL, help="model to use (default: %(default)s)")
    parser.add_argument(
        "--full", action=argparse.BooleanOptionalAction, default=cfg.FULL, help="the model trained on the full dataset"
    )
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best", help="which saved model to use")
    return parser.parse_args()


def main():
    args = parse_args()
    missing = [str(f) for f in args.files if not f.is_file()]
    if missing:
        sys.exit(f"File not found: {', '.join(missing)}")

    run_name = f"{args.model}_full" if args.full else args.model
    device = cfg.get_device()
    model, vocab, ckpt = load_run(Path(cfg.OUT_DIR) / run_name, args.model, args.checkpoint, device)

    with tempfile.TemporaryDirectory() as work_dir:
        for path in args.files:
            print(f"{path}: {predict(model, vocab, ckpt, load_image(path, Path(work_dir)), device)}")


if __name__ == "__main__":
    main()
