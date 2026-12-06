import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw
from tqdm import tqdm

NS = "{http://www.w3.org/2003/InkML}"


# Parse a MathWriting InkML file, returning (strokes, latex).
def parse_mathwriting_inkml(inkml_path):
    root = ET.parse(inkml_path).getroot()

    # Expression-level labels are direct children of <ink>; prefer the normalized one
    labels = {
        el.get("type"): (el.text or "").strip()
        for el in root.findall(f"{NS}annotation")
    }
    latex = labels.get("normalizedLabel") or labels.get("label") or ""

    # Each <trace> is one stroke: comma-separated "x y t" points
    strokes = []
    for trace in root.iter(f"{NS}trace"):
        if not trace.text:
            continue
        points = []
        for pt in trace.text.strip().split(","):
            coords = pt.split()
            # Invert Y so that up is positive; render_strokes_to_png flips it back
            points.append((float(coords[0]), -float(coords[1])))
        strokes.append(points)

    return strokes, latex


def render_strokes_to_png(
    strokes,
    png_path: Path,
    stroke_height: int = 32,
    line_width: int = 3,
    padding: int = 8,
    supersample: int = 4,
):
    # Scale the ink so the median stroke size maps to `stroke_height` pixels.
    # This keeps character size and line thickness consistent across samples,
    sizes = [
        max(
            max(y for _, y in s) - min(y for _, y in s),
            max(x for x, _ in s) - min(x for x, _ in s),
        )
        for s in strokes
    ]
    sizes = sorted(v for v in sizes if v > 0)
    median_size = sizes[len(sizes) // 2] if sizes else 1.0
    scale = stroke_height / median_size

    min_x = min(x for s in strokes for x, _ in s)
    max_y = max(y for s in strokes for _, y in s)
    width = max(x for s in strokes for x, _ in s) - min_x
    height = max_y - min(y for s in strokes for _, y in s)

    # Draw at `supersample`x resolution, then downsample for anti-aliasing
    k = supersample
    img_w = round(width * scale) + 2 * padding + 1
    img_h = round(height * scale) + 2 * padding + 1
    img = Image.new("L", (img_w * k, img_h * k), color=255)
    draw = ImageDraw.Draw(img)
    r = line_width * k / 2

    for stroke in strokes:
        # Y was inverted in parsing; flip back to image coordinates (Y down)
        pts = [
            (
                (x - min_x) * scale * k + padding * k,
                (max_y - y) * scale * k + padding * k,
            )
            for x, y in stroke
        ]
        if len(pts) > 1:
            draw.line(pts, fill=0, width=line_width * k, joint="curve")
        for px, py in (pts[0], pts[-1]):  # round caps (and single-point dots)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=0)

    img = img.resize((img_w, img_h), Image.LANCZOS)
    img.save(png_path)


def main():
    ap = argparse.ArgumentParser(
        description="Render MathWriting InkML to PNG + LaTeX .txt"
    )
    ap.add_argument(
        "--input",
        default="./data/mini_mathwriting_ink",
        help="folder of .inkml files (searched recursively)",
    )
    ap.add_argument(
        "--output",
        default="./data/mini_mathwriting",
        help="output folder; subfolders are mirrored",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="re-render even if the output folder has files",
    )
    ap.add_argument(
        "--sample",
        nargs="+",
        metavar="SPLIT=N",
        help="randomly keep N files per split, e.g. train=4000 valid=1000 test=1000 (order matters); unlisted splits are skipped",
    )
    ap.add_argument("--seed", type=int, default=42, help="random seed for --sample")
    args = ap.parse_args()

    input_root = Path(args.input)
    output_root = Path(args.output)

    if not input_root.exists():
        raise FileNotFoundError(f"Directory not found: {input_root.resolve()}")

    # Recursive, so <split>/*.inkml (train/valid/test/...) are all picked up
    inkml_files = sorted(input_root.rglob("*.inkml"))
    print(f"Found {len(inkml_files)} .inkml files under '{input_root}'.")

    if args.sample:
        # One RNG shared across splits, drawn in the order given; with seed 42 and
        # train=4000 valid=1000 test=1000 this reproduces the mini_mathwriting subset
        counts = {split: int(n) for split, n in (s.split("=") for s in args.sample)}
        rng = random.Random(args.seed)
        sampled = []
        for split, n in counts.items():
            split_files = [
                p
                for p in inkml_files
                if p.parent.relative_to(input_root).as_posix() == split
            ]
            if n > len(split_files):
                raise ValueError(
                    f"Asked for {n} '{split}' files but only {len(split_files)} exist"
                )
            sampled.extend(rng.sample(split_files, n))
        inkml_files = sorted(sampled)
        print(f"Sampled {len(inkml_files)} files with seed {args.seed}: {counts}")

    if (
        not args.overwrite
        and output_root.exists()
        and any(p.is_file() for p in output_root.rglob("*"))
    ):
        print(
            f"'{output_root}' already has files; skipping. Pass --overwrite to re-render."
        )
        return

    processed, no_label, no_ink = 0, [], []
    for inkml_path in tqdm(inkml_files):
        strokes, latex = parse_mathwriting_inkml(inkml_path)
        if not latex:
            no_label.append(inkml_path)

        # Mirror subfolders (e.g. mini_mathwriting_ink/train -> mini_mathwriting/train)
        rel_dir = inkml_path.parent.relative_to(input_root)
        target_dir = output_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        png_path = target_dir / f"{inkml_path.stem}.png"
        txt_path = target_dir / f"{inkml_path.stem}.txt"

        if strokes:
            render_strokes_to_png(strokes, png_path)
        else:
            no_ink.append(inkml_path)
        txt_path.write_text(latex, encoding="utf-8")
        processed += 1

    print(f"Done! Saved {processed} samples into '{output_root}'.")
    if no_label:
        print(f"Warning: {len(no_label)} files had no label, e.g. {no_label[0]}")
    if no_ink:
        print(
            f"Warning: {len(no_ink)} files had no strokes (no .png written), e.g. {no_ink[0]}"
        )


if __name__ == "__main__":
    main()
