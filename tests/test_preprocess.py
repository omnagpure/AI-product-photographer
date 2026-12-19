"""Tests for src/data/preprocess.py."""

import pytest
from conftest import blurry_photo, sharp_photo
from PIL import Image

from src.data import preprocess as pp


def test_center_crop_resize_gives_exact_square():
    out = pp.center_crop_resize(sharp_photo(0, (300, 200)), 1024)
    assert out.size == (1024, 1024)


def test_center_crop_keeps_the_centre():
    # Left third red, middle green, right blue: a centre crop of 300x100 is mostly green.
    img = Image.new("RGB", (300, 100))
    for x, colour in ((0, "red"), (100, "green"), (200, "blue")):
        img.paste(Image.new("RGB", (100, 100), colour), (x, 0))
    r, g, b = pp.center_crop_resize(img, 50).getpixel((25, 25))
    assert g > 100 and r < 50 and b < 50


def test_exif_rotation_is_applied(tmp_path):
    img = sharp_photo(1, (40, 20))  # landscape pixels
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation tag: "rotate 90 CW to display"
    path = tmp_path / "rotated.jpg"
    img.save(path, exif=exif)
    assert pp.load_image(path).size == (20, 40)  # shown as portrait


def test_sharp_image_scores_higher_than_blurry():
    assert pp.laplacian_variance(sharp_photo(3)) > 10 * pp.laplacian_variance(blurry_photo(3))


def test_blur_cutoff_is_relative_to_the_set():
    scores = [pp.laplacian_variance(sharp_photo(i)) for i in range(5)]
    scores.append(pp.laplacian_variance(blurry_photo(9)))
    cutoff = pp.blur_cutoff(scores)
    assert scores[-1] < cutoff  # the blurred one is flagged
    assert all(s >= cutoff for s in scores[:-1])  # sharp ones kept


def test_blur_cutoff_scales_with_scene():
    # A smooth studio set (low scores) must not be flagged wholesale.
    assert pp.blur_cutoff([31.0, 35.0, 37.0]) < 31.0
    assert pp.blur_cutoff([1.0, 2.0, 3.0]) == 10.0  # absolute floor


def test_dhash_same_for_slightly_brighter_copy():
    a = sharp_photo(5)
    b = Image.eval(a, lambda v: min(255, v + 4))
    assert pp.hamming(pp.dhash(a), pp.dhash(b)) <= 10


def test_dhash_differs_for_different_images():
    assert pp.hamming(pp.dhash(sharp_photo(6)), pp.dhash(sharp_photo(7))) > 10


def test_find_duplicates_keeps_first_drops_later():
    assert pp.find_duplicates([0b1111, 0b1110, 0b0000_1111_0000_0000], max_distance=1) == {1}


def test_split_holdout_is_deterministic_and_disjoint():
    names = [f"img_{i}.jpg" for i in range(10)]
    train1, hold1 = pp.split_holdout(names, 3, seed=42)
    train2, hold2 = pp.split_holdout(list(reversed(names)), 3, seed=42)
    assert hold1 == hold2 and train1 == train2  # input order does not matter
    assert len(hold1) == 3 and not set(hold1) & set(train1)
    assert sorted(train1 + hold1) == sorted(names)


def test_split_holdout_needs_enough_photos():
    with pytest.raises(ValueError):
        pp.split_holdout(["a.jpg", "b.jpg", "c.jpg"], 3)


def test_preprocess_product_end_to_end(raw_dir):
    train_dir, hold_dir = raw_dir.parent / "train", raw_dir.parent / "holdout"
    rep = pp.preprocess_product(raw_dir, train_dir, hold_dir, size=128, blur_check_size=128)
    assert rep.raw_count == 10
    assert list(rep.blurry) == ["img_blurry.jpg"]
    assert len(rep.duplicates) == 1 and "img_00" in rep.duplicates[0]
    assert len(rep.holdout) == 3 and len(rep.train) == 5
    saved = list(train_dir.glob("*.png")) + list(hold_dir.glob("*.png"))
    assert len(saved) == 8
    assert all(Image.open(p).size == (128, 128) for p in saved)


def test_preprocess_rerun_removes_stale_files(raw_dir):
    train_dir, hold_dir = raw_dir.parent / "train", raw_dir.parent / "holdout"
    (train_dir).mkdir(parents=True)
    (train_dir / "old_photo.png").write_bytes(b"stale")
    pp.preprocess_product(raw_dir, train_dir, hold_dir, size=64, blur_check_size=64)
    assert not (train_dir / "old_photo.png").exists()


def test_product_bbox_crop_finds_the_product():
    img = Image.new("RGB", (100, 100), "white")
    img.paste(Image.new("RGB", (20, 40), (200, 30, 30)), (30, 10))
    assert pp.product_bbox_crop(img).size == (20, 40)


def test_rotated_views_of_a_studio_product_are_not_duplicates():
    # Same silhouette, different surface pattern (like a vase turned 18 degrees).
    def view(seed):
        img = Image.new("RGB", (200, 200), "white")
        img.paste(sharp_photo(seed, (60, 120)), (70, 40))
        return img

    a, b = view(1), view(2)
    assert pp.hamming(pp.dhash(pp.product_bbox_crop(a)), pp.dhash(pp.product_bbox_crop(b))) > 10
