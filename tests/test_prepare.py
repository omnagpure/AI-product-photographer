"""End-to-end test of the Phase 1 prep command, class images and data card (all fakes)."""

import json
from types import SimpleNamespace

from PIL import Image

from src.config import DataPrepSettings, load_products
from src.data.class_images import class_prompt, generate_class_images
from src.data.data_card import build_data_card
from src.data.prepare import prepare_product, summarize


def _fake_segmenter(img):
    rgba = img.convert("RGBA")
    rgba.putalpha(255)
    return rgba


def test_prepare_product_end_to_end(raw_dir, tmp_path):
    report = prepare_product(
        "bottle",
        "bottle",
        products_dir=raw_dir.parent.parent,
        settings=DataPrepSettings(size=64, blur_check_size=64, min_train_images=5),
        segmenter=_fake_segmenter,
        captioner=lambda img: "a bottle on a desk",
        reports_dir=tmp_path / "reports",
    )
    base = raw_dir.parent
    assert report["checks"] == {
        "train_images": 5,
        "holdout_images": 3,
        "enough_train_images": True,
        "all_captioned": True,
        "has_cutouts": True,
    }
    assert len(list((base / "cutout").glob("*_mask.png"))) == 8  # train + holdout
    assert (base / "train" / f"{report['preprocess']['train'][0][:-4]}.txt").exists()
    saved = json.loads((tmp_path / "reports" / "bottle.json").read_text())
    assert saved["identifier"] == "sks bottle"
    assert "train / holdout:  5 / 3" in summarize(report)


def test_prepare_flags_too_few_training_images(raw_dir, tmp_path):
    report = prepare_product(
        "bottle",
        "bottle",
        products_dir=raw_dir.parent.parent,
        settings=DataPrepSettings(size=64, blur_check_size=64),  # default needs 12
        skip_bg=True,
        skip_caption=True,
        reports_dir=tmp_path,
    )
    assert report["checks"]["enough_train_images"] is False
    assert report["checks"]["all_captioned"] is False


def test_products_yaml_is_valid():
    products = load_products()
    assert products
    for info in products.values():
        assert info["class_noun"] and info["description"]


def test_data_card_lists_prepared_and_pending_products(raw_dir, tmp_path):
    prepare_product(
        "bottle",
        "bottle",
        products_dir=raw_dir.parent.parent,
        settings=DataPrepSettings(size=64, blur_check_size=64),
        skip_bg=True,
        captioner=lambda img: "a bottle",
        reports_dir=tmp_path,
    )
    products = {
        "bottle": {"class_noun": "bottle", "description": "x"},
        "mug": {"class_noun": "mug", "description": "y"},
    }
    card = build_data_card(products, tmp_path)
    assert "| bottle | bottle |" in card
    assert "Not prepared yet: mug." in card


def test_class_images_are_resumable(tmp_path):
    calls = []

    def fake_generate(pipe, prompt, settings, num_images, device):
        calls.append((prompt, settings.seed))
        return SimpleNamespace(images=[Image.new("RGB", (8, 8))], seconds_per_image=1.0)

    first = generate_class_images(None, "bottle", tmp_path, 3, generate_fn=fake_generate)
    again = generate_class_images(None, "bottle", tmp_path, 5, generate_fn=fake_generate)
    assert first["generated"] == 3
    assert again["generated"] == 2 and again["skipped_existing"] == 3
    assert [s for _, s in calls] == [42, 43, 44, 45, 46]  # one fixed seed per image
    assert calls[0][0] == class_prompt("bottle") == "a photo of a bottle"
