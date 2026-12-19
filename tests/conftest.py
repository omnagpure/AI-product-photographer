"""Shared test helpers: tiny synthetic "photos" so tests need no real data or GPU."""

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter


def sharp_photo(seed: int, size=(300, 200)) -> Image.Image:
    """A detailed random image (lots of edges) that differs per seed.

    Built from 16x16 random blocks: big enough that downscaling keeps the
    pattern (so the perceptual hash differs per seed), with hard block edges
    that make the Laplacian variance high (sharp).
    """
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, (size[1] // 16 + 1, size[0] // 16 + 1, 3), dtype=np.uint8)
    arr = np.kron(blocks, np.ones((16, 16, 1), dtype=np.uint8))[: size[1], : size[0]]
    return Image.fromarray(arr, "RGB")


def blurry_photo(seed: int, size=(300, 200)) -> Image.Image:
    return sharp_photo(seed, size).filter(ImageFilter.GaussianBlur(12))


def product_on_white(size=(64, 64)) -> Image.Image:
    """White background with a dark 'product' rectangle in the middle."""
    img = Image.new("RGB", size, "white")
    w, h = size
    ImageDraw.Draw(img).rectangle([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill=(30, 60, 90))
    return img


def fake_segmenter(img: Image.Image) -> Image.Image:
    """Stands in for rembg: foreground = dark pixels, with a soft (non-binary) alpha."""
    arr = np.asarray(img.convert("RGB")).astype(np.int32)
    dark = arr.sum(axis=2) < 600
    alpha = np.where(dark, 230, 10).astype(np.uint8)  # soft values, like U^2-Net edges
    rgba = np.dstack([arr.astype(np.uint8), alpha])
    return Image.fromarray(rgba, "RGBA")


@pytest.fixture
def raw_dir(tmp_path):
    """A raw/ folder with 8 distinct sharp photos, 1 blurry and 1 near-duplicate."""
    d = tmp_path / "products" / "bottle" / "raw"
    d.mkdir(parents=True)
    for i in range(8):
        sharp_photo(i).save(d / f"img_{i:02d}.jpg", quality=95)
    blurry_photo(100).save(d / "img_blurry.jpg", quality=95)
    # Near-duplicate of img_00: same scene, slightly brighter.
    dup = Image.eval(sharp_photo(0), lambda v: min(255, v + 4))
    dup.save(d / "img_00_dup.jpg", quality=95)
    return d
