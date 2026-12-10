"""Test suite. Run from the repo root with: python test.py"""

import sys

import pytest
import torch
from PIL import Image

from configs import config as cfg
from configs.config import seed_everything
from src.data.parser import parse_mathwriting_inkml, render_strokes_to_png
from src.model.decoder import TransformerTokenDecoder
from src.model.encoder import CNNTransformerEncoder, DenseNetEncoder
from src.model.densenet import DenseNetTransformer
from src.model.hybrid import HybridCNNTransformer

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
    "encoder_cls", [DenseNetEncoder, CNNTransformerEncoder]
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
DECODER
------------------------------------------------------------------------
"""

PAD, BOS, EOS = 0, 1, 2


# A tiny decoder in eval mode (no dropout), plus fake encoder output for 2 images
def make_decoder_and_features():
    torch.manual_seed(0)
    decoder = TransformerTokenDecoder(vocab_size=20, d_model=32, nhead=4, num_layers=2).eval()
    feat = torch.rand(2, 4, 6, 32)
    mask = torch.zeros(2, 4, 6, dtype=torch.bool)
    mask[1, :, 3:] = True  # right half of the second image is padding
    return decoder, feat, mask


@both_encoders
def test_encoder_and_decoder_train_together(encoder_cls):
    encoder = make_encoder(encoder_cls)
    decoder, _, _ = make_decoder_and_features()
    image_mask = torch.zeros(2, 64, 64, dtype=torch.bool)
    tokens = torch.tensor([[BOS, 5, 6, 7], [BOS, 8, PAD, PAD]])

    feat, mask = encoder(torch.rand(2, 1, 64, 64), image_mask)
    logits = decoder(feat, mask, tokens)
    logits.sum().backward()

    assert logits.shape == (2, 4, 20)  # batch, tokens, vocab
    assert logits.isfinite().all()
    for model in (encoder, decoder):
        missing = [name for name, p in model.named_parameters() if p.grad is None]
        assert missing == []


def test_decoder_cannot_see_future_tokens():
    decoder, feat, mask = make_decoder_and_features()
    tokens = torch.tensor([[BOS, 5, 6, 7], [BOS, 8, 9, 10]])
    changed = tokens.clone()
    changed[:, 3] = 15

    before, after = decoder(feat, mask, tokens), decoder(feat, mask, changed)

    assert torch.allclose(before[:, :3], after[:, :3], atol=1e-5)
    assert not torch.allclose(before[:, 3], after[:, 3], atol=1e-5)


def test_decoder_ignores_image_padding():
    decoder, feat, mask = make_decoder_and_features()
    tokens = torch.tensor([[BOS, 5, 6], [BOS, 8, 9]])
    changed = feat.clone()
    changed[mask] = 100.0

    before, after = decoder(feat, mask, tokens), decoder(changed, mask, tokens)

    assert torch.allclose(before, after, atol=1e-5)


def test_greedy_decode_stops_at_max_len():
    decoder, feat, mask = make_decoder_and_features()
    torch.nn.init.zeros_(decoder.proj.weight)
    decoder.proj.bias.data = torch.eye(20)[7]  # always predicts token 7, never EOS

    assert decoder.greedy_decode(feat, mask, max_len=3).tolist() == [[BOS, 7, 7, 7]] * 2


def test_greedy_decode_stops_at_eos():
    decoder, feat, mask = make_decoder_and_features()
    torch.nn.init.zeros_(decoder.proj.weight)
    decoder.proj.bias.data = torch.eye(20)[EOS]  # always predicts EOS

    assert decoder.greedy_decode(feat, mask, max_len=3).tolist() == [[BOS, EOS]] * 2


"""
------------------------------------------------------------------------
FULL MODELS
------------------------------------------------------------------------
"""

both_models = pytest.mark.parametrize(
    "model_cls", [DenseNetTransformer, HybridCNNTransformer]
)


# The models read their sizes from the config, so shrink it to keep the tests fast
@pytest.fixture
def tiny_config(monkeypatch):
    sizes = dict(D_MODEL=32, GROWTH_RATE=4, DENSE_LAYERS=2, MAX_LEN=32)
    sizes.update(ENC_HEADS=4, ENC_LAYERS=1, DEC_HEADS=4, DEC_LAYERS=1)
    sizes.update(ENC_DROPOUT=0.0, DEC_DROPOUT=0.0)
    for name, value in sizes.items():
        monkeypatch.setattr(cfg, name, value)


def make_model(model_cls, seed=0):
    torch.manual_seed(seed)
    return model_cls(vocab_size=20, pad_idx=PAD)


# Two fake images (the second is half padding) with labels of different lengths
def make_batch():
    torch.manual_seed(0)
    images = torch.rand(2, 1, 64, 64)
    image_mask = torch.zeros(2, 64, 64, dtype=torch.bool)
    image_mask[1, :, 32:] = True
    images[1, :, :, 32:] = 0.0
    labels = torch.tensor([[BOS, 5, 6, 7, EOS], [BOS, 8, EOS, PAD, PAD]])
    return images, image_mask, labels


@both_models
def test_model_can_overfit_one_batch(tiny_config, model_cls):
    model = make_model(model_cls)
    images, image_mask, labels = make_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD)

    for _ in range(50):
        logits = model(images, image_mask, labels[:, :-1])
        loss = loss_fn(logits.flatten(0, 1), labels[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert logits.shape == (2, 4, 20)  # batch, tokens, vocab
    assert loss.item() < 0.1

    # Reads back the labels, including <pad> after the shorter one ends
    preds = model.eval().greedy_decode(images, image_mask, max_len=10)
    assert preds.tolist() == labels.tolist()


@both_models
def test_model_greedy_decode_matches_forward(tiny_config, model_cls):
    model = make_model(model_cls).eval()
    model.decoder.proj.bias.data[[PAD, EOS]] = -100.0  # never stop early
    images, image_mask, _ = make_batch()

    preds = model.greedy_decode(images, image_mask, max_len=6)
    logits = model(images, image_mask, preds[:, :-1])

    assert preds.shape == (2, 7)  # <bos> + 6 tokens
    assert torch.equal(logits.argmax(-1), preds[:, 1:])


@both_models
def test_model_checkpoint_round_trip(tiny_config, model_cls, tmp_path):
    model, loaded = make_model(model_cls, seed=0), make_model(model_cls, seed=1)
    images, image_mask, labels = make_batch()
    model(images, image_mask, labels)  # in train mode, so the BatchNorm stats change too
    model.eval(), loaded.eval()
    expected = model(images, image_mask, labels)
    assert not torch.allclose(loaded(images, image_mask, labels), expected)

    torch.save(model.state_dict(), tmp_path / "model.pt")
    loaded.load_state_dict(torch.load(tmp_path / "model.pt"))

    assert torch.allclose(loaded(images, image_mask, labels), expected)


@both_models
def test_model_uses_the_image(tiny_config, model_cls):
    model = make_model(model_cls).eval()
    images, image_mask, labels = make_batch()

    before = model(images, image_mask, labels)
    after = model(1 - images, image_mask, labels)

    assert not torch.allclose(before, after, atol=1e-5)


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
