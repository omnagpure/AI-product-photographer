"""Tests for src/data/caption.py (fake captioner instead of BLIP)."""

from conftest import product_on_white

from src.data import caption as cap


def test_extract_scene_from_blip_style_caption():
    assert cap.extract_scene("a silver water bottle sitting on a wooden table") == (
        "on a wooden table"
    )


def test_extract_scene_prefers_longest_preposition():
    assert cap.extract_scene("a mug in front of a window") == "in front of a window"


def test_extract_scene_empty_when_no_scene():
    assert cap.extract_scene("a water bottle") == ""


def test_extract_scene_does_not_match_inside_words():
    # "into"/"onto"/"ink" must not count as "in"/"on".
    assert cap.extract_scene("a pink bottle") == ""


def test_dreambooth_caption_format():
    assert (
        cap.dreambooth_caption("a bottle on a desk.", "sks", "bottle")
        == "a photo of sks bottle on a desk"
    )
    assert cap.dreambooth_caption("a bottle", "sks", "bottle") == "a photo of sks bottle"


def _train_dir(tmp_path, n=3):
    d = tmp_path / "train"
    d.mkdir()
    for i in range(n):
        product_on_white().save(d / f"img_{i}.png")
    return d


def test_caption_folder_captions_every_image_with_token(tmp_path):
    d = _train_dir(tmp_path)
    cap.caption_folder(d, lambda img: "a bottle on a marble table", "sks", "bottle")
    txts = sorted(d.glob("*.txt"))
    assert len(txts) == 3
    assert all(t.read_text() == "a photo of sks bottle on a marble table" for t in txts)
    assert cap.validate_captions(d, "sks") == []


def test_caption_folder_keeps_hand_edited_captions(tmp_path):
    d = _train_dir(tmp_path, 1)
    (d / "img_0.txt").write_text("a photo of sks bottle on my hand-fixed desk")
    cap.caption_folder(d, lambda img: "something else", "sks", "bottle")
    assert (d / "img_0.txt").read_text() == "a photo of sks bottle on my hand-fixed desk"


def test_caption_folder_removes_orphan_captions(tmp_path):
    d = _train_dir(tmp_path, 1)
    (d / "deleted_photo.txt").write_text("a photo of sks bottle")
    cap.caption_folder(d, lambda img: "a bottle", "sks", "bottle")
    assert not (d / "deleted_photo.txt").exists()


def test_validate_captions_reports_missing_and_tokenless(tmp_path):
    d = _train_dir(tmp_path, 2)
    (d / "img_0.txt").write_text("a photo of a bottle")  # token missing
    problems = cap.validate_captions(d, "sks")
    assert any("img_0" in p and "missing identifier" in p for p in problems)
    assert any("img_1" in p and "no caption" in p for p in problems)


def test_validate_captions_token_must_be_whole_word(tmp_path):
    d = _train_dir(tmp_path, 1)
    (d / "img_0.txt").write_text("a photo of asks bottle")
    assert cap.validate_captions(d, "sks")


def test_extract_scene_skips_pronoun_phrases():
    assert cap.extract_scene("a blue vase with drips of paint on it") == ""
    assert cap.extract_scene("a black clock with gold numbers on it") == ""


def test_extract_scene_finds_real_scene_after_pronoun_phrase():
    assert cap.extract_scene("a mug with a logo on it on a wooden desk") == "on a wooden desk"


def test_scene_override_replaces_auto_scene(tmp_path):
    assert (
        cap.dreambooth_caption("a vase with drips on it", "sks", "vase", "on a white background")
        == "a photo of sks vase on a white background"
    )
