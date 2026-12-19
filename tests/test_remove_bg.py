"""Tests for src/data/remove_bg.py (fake segmenter instead of rembg)."""

import numpy as np
from conftest import fake_segmenter, product_on_white
from PIL import Image

from src.data import remove_bg as rb


def test_mask_is_binary_and_same_size():
    cutout, mask = rb.remove_background(product_on_white((64, 48)), fake_segmenter)
    assert mask.size == (64, 48) and mask.mode == "L"
    assert set(np.unique(np.asarray(mask))) <= {0, 255}


def test_cutout_has_alpha_channel():
    cutout, _ = rb.remove_background(product_on_white(), fake_segmenter)
    assert cutout.mode == "RGBA"


def test_mask_covers_the_product_only():
    _, mask = rb.remove_background(product_on_white((64, 64)), fake_segmenter)
    m = np.asarray(mask)
    assert m[32, 32] == 255  # centre = product
    assert m[2, 2] == 0  # corner = background
    assert 0.2 < rb.mask_coverage(mask) < 0.3  # rectangle is 1/4 of the image


def test_cutout_resized_if_segmenter_changes_size():
    def shrinking(img):
        return fake_segmenter(img).resize((10, 10))

    cutout, mask = rb.remove_background(product_on_white((64, 64)), shrinking)
    assert cutout.size == mask.size == (64, 64)


def test_remove_bg_folder_writes_cutouts_and_masks(tmp_path):
    src = tmp_path / "train"
    src.mkdir()
    product_on_white().save(src / "a.png")
    out = tmp_path / "cutout"
    out.mkdir()
    (out / "stale.png").write_bytes(b"old")
    coverage = rb.remove_bg_folder([src], out, fake_segmenter)
    assert sorted(p.name for p in out.iterdir()) == ["a.png", "a_mask.png"]
    assert Image.open(out / "a.png").mode == "RGBA"
    assert coverage["a.png"] > 0
