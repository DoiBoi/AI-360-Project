"""Test suite. Run from the repo root with: python test.py"""

import sys

import pytest
import torch
from PIL import Image

from configs.config import seed_everything
from src.data.parser import parse_mathwriting_inkml, render_strokes_to_png
from src.model.encoder import CoMEREncoder, EncoderWithTransformer

"""
------------------------------------------------------------------------
CONFIG
------------------------------------------------------------------------
"""


def test_seed_is_reproducible():
    seed_everything(0)
    first = torch.rand(3)
    seed_everything(0)
    assert torch.equal(first, torch.rand(3))


"""
------------------------------------------------------------------------
ENCODERS
------------------------------------------------------------------------
"""

both_encoders = pytest.mark.parametrize(
    "encoder_cls", [CoMEREncoder, EncoderWithTransformer]
)


# A tiny version of the encoder, so the tests run fast
def make_encoder(encoder_cls):
    torch.manual_seed(0)
    return encoder_cls(d_model=32, growth_rate=4, num_layers=2)


@both_encoders
@pytest.mark.parametrize("h, w", [(128, 512), (37, 101)])  # odd sizes catch rounding bugs
def test_encoder_output_shapes(encoder_cls, h, w):
    encoder = make_encoder(encoder_cls).eval()
    mask = torch.zeros(2, h, w, dtype=torch.bool)
    mask[1, :, w // 2 :] = True  # right half of the second image is padding

    feat, out_mask = encoder(torch.rand(2, 1, h, w), mask)

    assert feat.shape == (2, -(-h // 16), -(-w // 16), 32)  # size / 16, rounded up
    assert out_mask.shape == feat.shape[:3]
    assert feat.isfinite().all()
    assert not out_mask[0].any()  # no padding in the first image
    assert not out_mask[1, :, 0].any() and out_mask[1, :, -1].all()


@both_encoders
def test_encoder_parameters_all_get_gradients(encoder_cls):
    encoder = make_encoder(encoder_cls)
    mask = torch.zeros(2, 64, 64, dtype=torch.bool)

    feat, _ = encoder(torch.rand(2, 1, 64, 64), mask)
    feat.sum().backward()

    missing = [name for name, p in encoder.named_parameters() if p.grad is None]
    assert missing == []


"""
------------------------------------------------------------------------
INKML PARSER
------------------------------------------------------------------------
"""


def write_inkml(path, annotations):
    path.write_text(
        f"""<ink xmlns="http://www.w3.org/2003/InkML">
        {annotations}
        <trace>0 0 0,10 20 1</trace>
        <trace>5 5 2</trace>
        </ink>""",
        encoding="utf-8",
    )
    return path


def test_parser_reads_strokes_and_prefers_normalized_label(tmp_path):
    path = write_inkml(
        tmp_path / "a.inkml",
        '<annotation type="label">x^2</annotation>'
        '<annotation type="normalizedLabel">x^{2}</annotation>',
    )

    strokes, latex = parse_mathwriting_inkml(path)

    assert latex == "x^{2}"
    assert strokes == [[(0, 0), (10, -20)], [(5, -5)]]  # y is flipped, time is dropped


def test_parser_falls_back_to_raw_label(tmp_path):
    path = write_inkml(
        tmp_path / "a.inkml", '<annotation type="label">x^2</annotation>'
    )
    assert parse_mathwriting_inkml(path)[1] == "x^2"


def test_render_draws_black_ink_on_white(tmp_path):
    png_path = tmp_path / "a.png"

    # Horizontal line, 100 units long: scaled to 32 px, plus 8 px padding per side
    render_strokes_to_png([[(0, 0), (100, 0)]], png_path)

    with Image.open(png_path) as img:
        assert img.mode == "L"
        assert img.size == (49, 17)
        assert img.getpixel((0, 0)) == 255  # corner is background
        assert img.getpixel((24, 8)) < 50  # middle of the line is ink


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
