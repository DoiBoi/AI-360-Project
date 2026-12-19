"""Turn the CROHME test sets into the folders evaluate.py reads: python -m scripts.prepare_crohme

Each .inkml is drawn with the same renderer the MathWriting training images came from (so the images look like what the
model learned on, which the PNGs shipped with CROHME don't), and its LaTeX label is rewritten into MathWriting's style.
Output is <out>/crohme<set>/test/<name>.png and .txt. Then, for example:

    python -m scripts.evaluate --model hybrid --full --data-dir data/crohme2019 --split test
"""
import argparse
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from src.data.dataset import TOKEN_RE, Vocab
from src.data.parser import NS, parse_mathwriting_inkml, render_strokes_to_png

# name -> folder under --input holding that set's .inkml files
SETS = {
    "2016": "INKML/val/CROHME2016_test",
    "2019": "INKML/test/CROHME2019_test",
    "2023": "INKML/test/CROHME2023_test",
    "2023val": "INKML/val/CROHME2023_val",
}

"""
------------------------------------------------------------------------
LABELS: CROHME LaTeX -> MathWriting style (the model never saw braceless x^2 or \\leq)
------------------------------------------------------------------------
"""
# Written as plain letters in MathWriting (sin is the tokens s i n), but as commands in CROHME
FUNCTIONS = ["sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "lg", "exp", "lim", "max", "min", "sup", "inf", "det"]
# One token -> its MathWriting spelling (a list of tokens)
ALIASES = {
    r"\leq": [r"\le"], r"\geq": [r"\ge"], r"\neq": [r"\ne"], r"\to": [r"\rightarrow"],
    r"\dfrac": [r"\frac"], r"\tfrac": [r"\frac"], r"\bar": [r"\overline"],
    r"\lbrace": [r"\{"], r"\rbrace": [r"\}"], r"\lt": ["<"], r"\gt": [">"], r"\mid": ["|"], r"\ast": ["*"],
    r"\lvert": ["|"], r"\rvert": ["|"],
    **{rf"\{name}": list(name) for name in FUNCTIONS},
}
# MathWriting never uses these: sizing and spacing commands
DROPPED = {
    r"\left", r"\right", r"\limits", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\,", r"\;", r"\:", r"\!", r"\ ", r"\quad", r"\qquad", "~",
}
# Wrapped text commands: keep what's inside, drop the command (MathWriting has no \mathrm or \text)
TEXT_COMMANDS = {r"\mathrm", r"\text", r"\textrm", r"\mbox", r"\mathit", r"\rm"}
ONE_ARG = {r"\hat", r"\vec", r"\tilde", r"\overline", r"\underline", r"\dot", r"\mathbb"}  # braced in MathWriting


def take_arg(tokens, i):
    """The argument starting at tokens[i]: a {group} (without its braces) or a single token. Returns (tokens, next i)."""
    if i >= len(tokens):
        return [], i
    if tokens[i] != "{":
        return [tokens[i]], i + 1
    depth = 0
    for j in range(i, len(tokens)):
        depth += tokens[j] == "{"
        depth -= tokens[j] == "}"
        if depth == 0:
            return tokens[i + 1 : j], j + 1
    return tokens[i + 1 :], len(tokens)  # unbalanced: take the rest


def respell(tokens):
    """Swap aliases, expand function names, drop spacing, turn ' into ^{\\prime}."""
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t in DROPPED:
            pass
        elif t in TEXT_COMMANDS:
            if i + 1 < len(tokens) and tokens[i + 1] == "{":
                inner, i = take_arg(tokens, i + 1)
                out += respell(inner)
                continue
        elif t == "'":
            run = 0
            while i < len(tokens) and tokens[i] == "'":
                run, i = run + 1, i + 1
            out += ["^", "{", *[r"\prime"] * run, "}"]
            continue
        else:
            out += ALIASES.get(t, [t])
        i += 1
    return out


def add_braces(tokens):
    """Brace the arguments of ^ _ \\frac \\sqrt and the accent commands, as MathWriting always does."""
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        i += 1
        if t in ("^", "_") or t in ONE_ARG:
            arg, i = take_arg(tokens, i)
            out += [t, "{", *add_braces(arg), "}"]
        elif t == r"\frac":
            num, i = take_arg(tokens, i)
            den, i = take_arg(tokens, i)
            out += [t, "{", *add_braces(num), "}", "{", *add_braces(den), "}"]
        elif t == r"\sqrt":
            if i < len(tokens) and tokens[i] == "[":  # \sqrt[3]{x}: the index stays as it is
                end = tokens.index("]", i) if "]" in tokens[i:] else len(tokens) - 1
                out += [t, *tokens[i : end + 1]]
                i = end + 1
            else:
                out.append(t)
            arg, i = take_arg(tokens, i)
            out += ["{", *add_braces(arg), "}"]
        else:
            out.append(t)
    return out


def join(tokens):
    """Write tokens back out compactly, keeping the space that stops a command from swallowing a letter (\\alpha e)."""
    text = ""
    for t in tokens:
        if text and re.search(r"\\[a-zA-Z]+$", text) and t[0].isalpha():
            text += " "
        text += t
    return text


def normalize_label(latex):
    latex = latex.strip().strip("$").strip()
    return join(add_braces(respell(TOKEN_RE.findall(latex))))


"""
------------------------------------------------------------------------
MAIN
------------------------------------------------------------------------
"""

def read_truth(path):
    """The expression's LaTeX: the <annotation type="truth"> directly under <ink>, not the per-symbol ones inside."""
    root = ET.parse(path).getroot()
    for el in root.findall(f"{NS}annotation"):
        if el.get("type") == "truth":
            return (el.text or "").strip()
    return ""


def parse_args():
    parser = argparse.ArgumentParser(description="Render CROHME .inkml into png + txt folders for evaluate.py.")
    parser.add_argument("--input", default="./data/TC11_CROHME23", help="the CROHME folder (default: %(default)s)")
    parser.add_argument("--output", default="./data", help="folders crohme<set>/test go here (default: %(default)s)")
    parser.add_argument("--sets", nargs="+", choices=list(SETS), default=["2016", "2019", "2023"],
                        help="which sets to prepare (default: 2016 2019 2023)")
    parser.add_argument("--vocab", default="./checkpoints/hybrid_full/vocab.txt",
                        help="vocab.txt of a trained model, only used to report tokens it can't produce")
    parser.add_argument("--raw", action="store_true", help="keep the labels exactly as CROHME wrote them (minus $)")
    parser.add_argument("--limit", type=int, help="only prepare this many random files per set, for a quick test")
    parser.add_argument("--seed", type=int, default=42, help="seed for --limit")
    parser.add_argument("--overwrite", action="store_true", help="re-render files that already exist")
    return parser.parse_args()


def main():
    args = parse_args()
    vocab = Vocab.load(args.vocab) if Path(args.vocab).exists() else None
    if vocab is None:
        print(f"No vocab at {args.vocab}, so unknown tokens won't be reported.")

    for name in args.sets:
        source = Path(args.input) / SETS[name]
        target = Path(args.output) / f"crohme{name}" / "test"
        files = sorted(source.glob("*.inkml"))
        if not files:
            raise FileNotFoundError(f"No .inkml files in {source.resolve()}")
        if args.limit:
            files = sorted(random.Random(args.seed).sample(files, min(args.limit, len(files))))
        target.mkdir(parents=True, exist_ok=True)

        written, skipped, unknown, examples = 0, [], Counter(), []
        for path in tqdm(files, desc=f"crohme{name}"):
            png, txt = target / f"{path.stem}.png", target / f"{path.stem}.txt"
            if not args.overwrite and png.exists() and txt.exists():
                written += 1
                continue
            try:
                strokes, _ = parse_mathwriting_inkml(path)  # strokes only; the label is read below
                truth = read_truth(path)
            except (ET.ParseError, ValueError, IndexError) as error:
                skipped.append((path.name, f"unreadable: {error}"))
                continue
            label = truth.strip().strip("$").strip() if args.raw else normalize_label(truth)
            if not strokes or not label:
                skipped.append((path.name, "no ink" if not strokes else "no label"))
                continue
            render_strokes_to_png(strokes, png)
            txt.write_text(label, encoding="utf-8")
            written += 1
            if len(examples) < 4:
                examples.append((truth, label))
            if vocab:
                unknown.update(t for t in TOKEN_RE.findall(label) if t not in vocab.stoi)

        print(f"crohme{name}: {written} samples in {target} ({len(skipped)} skipped)")
        for before, after in examples:
            print(f"    {before}\n -> {after}")
        for file, why in skipped[:3]:
            print(f"  skipped {file}: {why}")
        if unknown:
            total = sum(unknown.values())
            print(f"  {total} label tokens aren't in the model's vocab (it can never get these right): "
                  + ", ".join(f"{t} x{n}" for t, n in unknown.most_common(12)))


if __name__ == "__main__":
    main()
