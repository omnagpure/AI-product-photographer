"""DreamBooth benchmark config/download and the OCR text-legibility metric (offline)."""

import math

import pytest

from src.evaluation import text_legibility as tl


def test_words_lowercase_alphanumeric():
    assert tl.words("De PARIS, 1965!") == ["de", "paris", "1965"]


def test_legibility_all_found():
    assert tl.legibility("De PARIS 1965", ["12", "De PARIS", "1965", "3"]) == 1.0


def test_legibility_one_misread_letter_still_counts():
    # "PARlS" (l instead of I) is 80% similar to "paris" -> counted
    assert tl.legibility("De PARIS 1965", ["De PARlS", "1965"]) == 1.0


def test_legibility_garbled_word_not_counted():
    assert tl.legibility("De PARIS 1965", ["De", "PXQRZ", "1965"]) == pytest.approx(2 / 3)


def test_legibility_no_text_read():
    assert tl.legibility("De PARIS 1965", []) == 0.0
    assert math.isnan(tl.legibility("", ["x"]))


def test_score_images_averages_over_images():
    reads = {"a": ["De PARIS 1965"], "b": []}
    assert tl.score_images(["a", "b"], "De PARIS 1965", lambda im: reads[im]) == 0.5


def test_load_products_benchmark_is_opt_in():
    from src.config import load_products

    main = load_products()
    both = load_products(include_benchmark=True)
    assert not any(k.startswith("db_") for k in main)
    assert {"db_can", "db_clock", "db_teapot"} <= set(both)
    assert set(main) <= set(both)
    assert both["db_can"]["num_holdout"] == 0
    assert main["clock"]["expected_text"] == "De PARIS 1965"


def test_download_subject_writes_files_and_attribution(tmp_path, monkeypatch):
    from src.data import dreambooth_bench as db

    fetched = []

    class Resp:
        def __init__(self, url):
            fetched.append(url)

        def read(self):
            return b"jpegbytes"

    monkeypatch.setattr(db.urllib.request, "urlopen", lambda url, timeout=60: Resp(url))
    raw = tmp_path / "db_can" / "raw"
    names = db.download_subject("db_can", "can", raw, names=["00.jpg", "01.jpg"])
    assert names == ["00.jpg", "01.jpg"]
    assert sorted(p.name for p in raw.iterdir()) == ["db_can_00.jpg", "db_can_01.jpg"]
    assert fetched[0].endswith("/dataset/can/00.jpg")
    src = (tmp_path / "db_can" / "SOURCE.md").read_text(encoding="utf-8")
    assert "CC-BY-4.0" in src and "Ruiz" in src
    # second call downloads nothing new (resumable)
    db.download_subject("db_can", "can", raw, names=["00.jpg", "01.jpg"])
    assert len(fetched) == 2


def test_benchmark_prompts_are_the_papers_25():
    from src.config import BENCHMARK_PROMPTS_FILE
    from src.generate.run import load_prompts

    full = load_prompts(BENCHMARK_PROMPTS_FILE, quick=False)
    quick = load_prompts(BENCHMARK_PROMPTS_FILE, quick=True)
    assert len(full["prompts"]) == 25
    assert len(quick["prompts"]) == 10
    assert all("{subject}" in p["text"] for p in full["prompts"])


def test_reference_paths_fall_back_to_all_photos_without_holdout(tmp_path, monkeypatch):
    from src.evaluation import evaluate as ev

    train = tmp_path / "train"
    holdout = tmp_path / "holdout"
    train.mkdir()
    holdout.mkdir()
    (train / "a.png").write_bytes(b"x")
    monkeypatch.setattr(ev, "product_dirs", lambda p: {"train": train, "holdout": holdout})
    paths, kind = ev.reference_paths("db_can")
    assert [p.name for p in paths] == ["a.png"] and "DreamBooth" in kind
    (holdout / "h.png").write_bytes(b"x")
    assert ev.reference_paths("vase") == ([holdout / "h.png"], "holdout")


def test_results_markdown_shows_legibility_and_benchmark():
    from src.evaluation.evaluate import results_markdown

    m = {"dino": 0.5, "clip_i": 0.8, "clip_t": 0.3, "diversity": 0.2, "seconds_per_image": 20.0}
    summary = {
        "per_approach": {"A": {**m, "text_legibility": 0.5}},
        "per_approach_product": {
            "A|clock": {**m, "text_legibility": 0.5},
            "A|vase": {**m, "text_legibility": None},
        },
        "benchmark": {"per_approach_product": {"A|db_can": m}},
    }
    md = results_markdown(summary, ["clock", "vase"])
    assert "## Text legibility (OCR)" in md and "| clock |" in md
    assert "## DreamBooth benchmark" in md and "db_can" in md
