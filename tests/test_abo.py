"""Tests for ABO view selection and the pad-to-square mode (no network)."""

import numpy as np
import pytest
from PIL import Image

from src.data.abo import select_views, write_source_file
from src.data.preprocess import border_color, pad_to_square_resize, to_square


def test_full_circle_views_are_evenly_spaced_and_unique():
    views = select_views(72, 20)
    assert len(views) == 20 and len(set(views)) == 20
    assert views[0] == 0 and max(views) < 72
    gaps = np.diff(views)
    assert gaps.min() >= 3 and gaps.max() <= 4  # 72/20 = 3.6 frames = 18 degrees


def test_arc_views_stay_inside_the_arc():
    views = select_views(72, 20, (-60, 60))
    angles = [v * 5 if v * 5 <= 180 else v * 5 - 360 for v in views]
    assert min(angles) == -60 and max(angles) == 60
    assert all(-60 <= a <= 60 for a in angles)


def test_arc_with_fewer_frames_than_requested_returns_all():
    assert len(select_views(72, 50, (-20, 20))) == 9  # -20..20 in 5 degree steps


def test_source_file_has_attribution(tmp_path):
    write_source_file(tmp_path, "vase", {"abo_spin_id": "abc", "abo_item": "Vase"}, [0, 36], 72)
    text = (tmp_path / "SOURCE.md").read_text()
    assert "CC BY 4.0" in text and "abc" in text and "0, 180" in text


def test_border_color_is_background():
    img = Image.new("RGB", (40, 60), (250, 250, 250))
    img.paste(Image.new("RGB", (20, 30), (10, 120, 130)), (10, 15))
    assert border_color(img) == (250, 250, 250)


def test_pad_keeps_whole_tall_product():
    # Tall image: red product touching top and bottom edges.
    img = Image.new("RGB", (50, 100), "white")
    img.paste(Image.new("RGB", (20, 100), "red"), (15, 0))
    out = pad_to_square_resize(img, 100)
    a = np.asarray(out)
    assert out.size == (100, 100)
    red_rows = np.where((a[:, :, 0] > 200) & (a[:, :, 1] < 80))[0]
    assert red_rows.min() <= 1 and red_rows.max() >= 98  # product not cropped
    assert tuple(a[50, 2]) == (255, 255, 255)  # padding is background white


def test_to_square_rejects_unknown_mode():
    with pytest.raises(ValueError):
        to_square(Image.new("RGB", (10, 10)), 8, "stretch")
