"""Tests for the watermark, AI metadata, contact shadow and prompt filter."""

import io

import numpy as np
import pytest
from conftest import sharp_photo
from PIL import Image

from src.api.safety import check_prompt
from src.generate import postprocess as pp


@pytest.fixture
def photo():
    return sharp_photo(3, (256, 256))


def test_watermark_round_trip(photo):
    detected, acc = pp.detect_watermark(pp.embed_watermark(photo))
    assert detected and acc == 1.0


def test_unmarked_image_is_not_detected(photo):
    detected, acc = pp.detect_watermark(photo)
    assert not detected and acc < 0.9


def test_watermark_survives_png_and_jpeg(photo):
    marked = pp.embed_watermark(photo)
    for fmt, kw in (("PNG", {}), ("JPEG", {"quality": 90})):
        buf = io.BytesIO()
        marked.save(buf, format=fmt, **kw)
        assert pp.detect_watermark(Image.open(buf))[0], fmt


def test_watermark_is_invisible(photo):
    diff = np.abs(np.asarray(pp.embed_watermark(photo)).astype(int) - np.asarray(photo).astype(int))
    assert diff.mean() < 3  # average change of a few grey levels out of 255


def test_png_metadata_marks_image_as_ai(tmp_path, photo):
    path = tmp_path / "out.png"
    pp.save_with_metadata(photo, path, {"seed": 42})
    info = Image.open(path).info
    assert info["ai_generated"] == "true" and info["seed"] == "42"


def test_contact_shadow_darkens_below_product_only():
    img = Image.new("RGB", (100, 100), "white")
    mask = Image.new("L", (100, 100), 0)
    mask.paste(255, (40, 20, 60, 70))
    out = np.asarray(pp.add_contact_shadow(img, mask, opacity=0.5, blur=3)).astype(int)
    assert out[71, 50].sum() < 3 * 255  # just under the base: darker
    assert out[45, 50].sum() == 3 * 255  # product pixels untouched
    assert out[5, 5].sum() == 3 * 255  # far away: untouched


@pytest.mark.parametrize(
    "prompt",
    ["a woman holding the vase", "vase with a gun", "nude model", "Portrait of a man", "two hands"],
)
def test_prompt_filter_blocks(prompt):
    ok, reason = check_prompt(prompt)
    assert not ok and reason


@pytest.mark.parametrize(
    "prompt",
    ["on a marble table, morning sunlight", "vase with a handle on a shelf", "manicured garden"],
)
def test_prompt_filter_allows_product_prompts(prompt):
    assert check_prompt(prompt) == (True, None)
