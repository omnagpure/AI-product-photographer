"""Tests for src/generate/compose.py (placement, edges, feathering, paste-back)."""

import numpy as np
from PIL import Image

from src.generate import compose as c


def cutout(w=40, h=80, color=(200, 30, 30)):
    """RGBA: opaque coloured product in the middle of transparent margins."""
    img = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0))
    img.paste(Image.new("RGBA", (w, h), (*color, 255)), (10, 10))
    return img


def test_place_product_scales_to_height_fraction():
    placed, mask = c.place_product(cutout(), 200, height_frac=0.5)
    ys, xs = np.where(np.asarray(mask) == 255)
    assert placed.size == mask.size == (200, 200)
    assert abs((ys.max() - ys.min() + 1) - 100) <= 1  # half of 200
    assert abs((xs.min() + xs.max()) / 2 - 100) <= 1  # centred


def test_place_product_mask_is_binary():
    _, mask = c.place_product(cutout(), 128)
    assert set(np.unique(np.asarray(mask))) <= {0, 255}


def test_place_product_rejects_empty_cutout():
    import pytest

    with pytest.raises(ValueError):
        c.place_product(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))


def test_on_background_fills_transparency():
    placed, _ = c.place_product(cutout(), 100)
    flat = c.on_background(placed, (255, 255, 255))
    assert flat.mode == "RGB" and flat.getpixel((0, 0)) == (255, 255, 255)


def test_canny_finds_product_outline():
    placed, mask = c.place_product(cutout(), 128)
    edges = np.asarray(c.canny_edges(c.on_background(placed)))
    assert edges.shape == (128, 128, 3)
    assert edges.max() == 255 and edges[0, 0, 0] == 0  # edges exist, corner empty


def test_paste_back_keeps_real_pixels_inside_mask():
    placed, mask = c.place_product(cutout(), 128)
    product = c.on_background(placed)
    generated = Image.new("RGB", (128, 128), (0, 128, 0))
    out = np.asarray(c.paste_back(generated, product, mask, erode_px=3, blur_px=4))
    core = np.asarray(mask.filter(__import__("PIL.ImageFilter").ImageFilter.MinFilter(17))) == 255
    assert core.any()
    assert (out[core] == np.asarray(product)[core]).all()  # exact real pixels
    assert tuple(out[2, 2]) == (0, 128, 0)  # background from the generation


def test_paste_back_edges_are_blended_not_hard():
    placed, mask = c.place_product(cutout(), 128)
    product = c.on_background(placed)
    out = np.asarray(c.paste_back(Image.new("RGB", (128, 128), (0, 0, 255)), product, mask))
    # Along a row through the product, some pixels are a mix of red and blue.
    row = out[64]
    mixed = (row[:, 0] > 20) & (row[:, 2] > 20)
    assert mixed.any()


def test_feather_mask_core_stays_full():
    _, mask = c.place_product(cutout(), 128)
    f = np.asarray(c.feather_mask(mask, 3, 4))
    assert f.max() == 255 and ((f > 0) & (f < 255)).any()


def test_color_match_strength_zero_is_identity():
    _, mask = c.place_product(cutout(), 64)
    prod = Image.new("RGB", (64, 64), (100, 100, 100))
    ref = Image.new("RGB", (64, 64), (200, 50, 50))
    assert np.array_equal(np.asarray(c.color_match(prod, ref, mask, 0)), np.asarray(prod))


def test_color_match_moves_toward_reference():
    _, mask = c.place_product(cutout(), 64)
    rng = np.random.default_rng(0)
    prod = Image.fromarray(rng.integers(90, 110, (64, 64, 3), dtype=np.uint8))
    ref = Image.fromarray(rng.integers(190, 210, (64, 64, 3), dtype=np.uint8))
    out = np.asarray(c.color_match(prod, ref, mask, 0.5)).astype(float)
    m = np.asarray(mask) > 0
    assert 130 < out[m].mean() < 170  # about halfway from ~100 to ~200
