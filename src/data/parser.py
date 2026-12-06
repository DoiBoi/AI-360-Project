import os
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
from tqdm import tqdm


def parse_mathwriting_inkml(inkml_path):
    tree = ET.parse(inkml_path)
    root = tree.getroot()
    ns = {"inkml": "http://www.w3.org/2003/InkML"}

    # Extract ground-truth LaTeX label
    label_el = root.find('.//inkml:annotation[@type="normalizedLabel"]', ns)
    if label_el is None:
        label_el = root.find('.//inkml:annotation[@type="label"]', ns)
    latex = label_el.text.strip() if label_el is not None else ""

    # Extract stroke coordinates (x, y)
    strokes = []
    for trace in root.findall(".//inkml:trace", ns):
        points = []
        for pt in trace.text.strip().split(","):
            coords = pt.strip().split()
            # Invert Y-axis because InkML Y increases downward
            points.append((float(coords[0]), -float(coords[1])))
        strokes.append(points)

    return strokes, latex


# Example usage & quick plot
def render_strokes_to_png(strokes, png_path: Path, dpi: int = 150):
    fig, ax = plt.subplots(figsize=(4, 2), dpi=dpi)
    for stroke in strokes:
        xs, ys = zip(*stroke)
        ax.plot(xs, ys, color="black", linewidth=2, solid_capstyle="round")

    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)  # prevent memory leak


def main():
    input_root = Path("./mini_mathwriting_ink")
    output_root = Path("./mini_mathwriting")

    if not input_root.exists():
        raise FileNotFoundError(f"Directory not found: {input_root.resolve()}")

    # Matches strictly one level down: ./mini-mathwriting/<subfolder>/*.inkml
    inkml_files = sorted(input_root.glob("*/*.inkml"))
    print(f"Found {len(inkml_files)} .inkml files under '{input_root}'.")

    # Skip parsing if files exist in output root
    output_files = [p for p in output_root.rglob("*") if p.is_file()]
    if (len(output_files) > 1):
        return

    processed = 0
    for inkml_path in tqdm(inkml_files):
        strokes, latex = parse_mathwriting_inkml(inkml_path)

        # Mirror subfolder path into ./mini-results (e.g., mini-mathwriting/train -> mini-results/train)
        rel_dir = inkml_path.parent.relative_to(input_root)
        target_dir = output_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        png_path = target_dir / f"{inkml_path.stem}.png"
        txt_path = target_dir / f"{inkml_path.stem}.txt"

        if strokes:
            render_strokes_to_png(strokes, png_path)
        txt_path.write_text(latex, encoding="utf-8")

        processed += 1
        if processed % 500 == 0:
            print(f"Processed {processed}/{len(inkml_files)} files...")

    print(f"Done! Saved {processed} .png and .txt pairs into '{output_root}'.")


if __name__ == "__main__":
    main()

