"""Tests for metrics maths, results report, human eval, training args, prompts and gallery."""

import json
import math

import numpy as np
import pytest
from PIL import Image

from src.config import TrainingSettings
from src.evaluation import evaluate as ev
from src.evaluation import human_eval as he
from src.evaluation import metrics as m
from src.generate import run
from src.train import train_lora as tl


# --- metrics ----------------------------------------------------------------
def test_similarity_of_embedding_with_itself_is_one():
    e = np.random.default_rng(0).normal(size=(3, 16))
    assert np.allclose(np.diag(m.cosine_matrix(e, e)), 1.0)


def test_unrelated_embeddings_score_lower():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(1, 64))
    near = a + 0.1 * rng.normal(size=(1, 64))  # same product, slightly different photo
    assert m.mean_similarity(a, near) > 0.9
    assert m.mean_similarity(a, rng.normal(size=(1, 64))) < m.mean_similarity(a, near) - 0.5


def test_mean_pairwise_distance_zero_for_copies():
    assert m.mean_pairwise_distance([1, 1, 1], lambda x, y: abs(x - y)) == 0
    assert math.isnan(m.mean_pairwise_distance([1], lambda x, y: 0))


def test_as_features_handles_both_transformers_apis():
    from types import SimpleNamespace

    t = SimpleNamespace(float=lambda: "tensor")  # stands in for a torch tensor (CI has no torch)
    assert m._as_features(t) is t  # transformers < 5: a tensor
    assert m._as_features(SimpleNamespace(pooler_output=t)) is t  # 5.x: output object


def test_diversity_zero_for_copies_and_positive_for_different():
    e = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert m.diversity(e) == pytest.approx(0.0, abs=1e-9)
    assert m.diversity(np.array([[1.0, 0.0], [0.0, 1.0]])) == pytest.approx(1.0)
    assert math.isnan(m.diversity(e[:1]))


def test_clip_t_prompt_drops_identifier():
    assert m.clip_t_prompt("photo of sks vase on a table") == "photo of vase on a table"


def test_score_group_with_fake_embedders():
    def emb(imgs):  # embedding = mean colour
        return np.array([np.asarray(i, dtype=float).mean(axis=(0, 1)) for i in imgs])

    red = [Image.new("RGB", (4, 4), (250, 10, 10))] * 2
    out = m.score_group(
        red,
        "sks vase",
        red,
        {"dino": emb, "clip_i": emb},
        lambda t: np.array([[250.0, 10, 10]]),
        emb,
        emb,
    )
    assert out["dino"] == pytest.approx(1.0) and out["clip_t"] == pytest.approx(1.0)
    assert out["diversity"] == pytest.approx(0.0, abs=1e-9)  # identical images = no diversity


# --- evaluation report ------------------------------------------------------------
ROWS = [
    {
        "approach": "A",
        "product": "vase",
        "prompt_id": "p1",
        "dino": 0.5,
        "clip_i": 0.8,
        "clip_t": 0.3,
        "diversity": 0.4,
        "seconds_per_image": 30.0,
    },
    {
        "approach": "C",
        "product": "vase",
        "prompt_id": "p1",
        "dino": 0.7,
        "clip_i": 0.9,
        "clip_t": 0.28,
        "diversity": 0.3,
        "seconds_per_image": 40.0,
    },
]


def test_summarize_means_per_approach():
    s = ev.summarize(ROWS)
    assert s["per_approach"]["C"]["dino"] == 0.7
    assert s["per_approach_product"]["A|vase"]["seconds_per_image"] == 30.0


def test_results_markdown_contains_numbers_from_summary():
    md = ev.results_markdown(
        ev.summarize(ROWS), ["vase"], {"C": {"fidelity": 0.6, "listing": 0.55}}
    )
    assert "| C: Hybrid (LoRA + ControlNet + paste-back) | 0.700 |" in md
    assert "60%" in md and "grids/vase.jpg" in md


def test_read_manifest_keeps_latest_record(tmp_path):
    p = tmp_path / "manifest.jsonl"
    rec = {"approach": "A", "product": "vase", "prompt_id": "p", "seed": 42}
    p.write_text(
        json.dumps({**rec, "seconds_per_image": 1})
        + "\n"
        + json.dumps({**rec, "seconds_per_image": 2})
        + "\n"
    )
    rows = ev.read_manifest(p)
    assert len(rows) == 1 and rows[0]["seconds_per_image"] == 2


# --- human eval -------------------------------------------------------------------
def _records():
    return [
        {"approach": a, "product": "vase", "prompt_id": f"p{i}", "seed": 42}
        for a in ("A", "B", "C")
        for i in range(5)
    ]


def test_build_pairs_is_deterministic_and_mixed():
    p1, p2 = he.build_pairs(_records(), 10), he.build_pairs(_records(), 10)
    assert p1 == p2 and len(p1) == 10
    assert all(p["left"] != p["right"] for p in p1)


def test_win_rates():
    pairs = [{"pair_id": 1, "left": "A", "right": "C"}, {"pair_id": 2, "left": "C", "right": "B"}]
    resp = [
        {"pair_id": "1", "fidelity": "right", "listing": "left"},
        {"pair_id": "2", "fidelity": "left", "listing": "left"},
    ]
    r = he.win_rates(pairs, resp)
    assert r["C"]["fidelity"] == 1.0 and r["A"]["fidelity"] == 0.0
    assert r["C"]["listing"] == 0.5 and r["B"]["listing"] == 0.0


# --- training args ----------------------------------------------------------------
def test_build_args_contains_memory_savers_and_prior(tmp_path):
    t = TrainingSettings()
    args = tl.build_args(
        tmp_path / "s.py",
        tmp_path,
        tmp_path / "out",
        "a photo of sks vase",
        "vase",
        tmp_path / "cls",
        t,
        500,
    )
    joined = " ".join(args)
    for flag in (
        "--gradient_checkpointing",
        "--use_8bit_adam",
        "--with_prior_preservation",
        "--mixed_precision fp16",
        "--rank 16",
        "--max_train_steps 500",
        "--seed 42",
    ):
        assert flag in joined
    assert "--train_text_encoder" not in joined
    assert args[args.index("--class_prompt") + 1] == "a photo of a vase"


def test_build_args_ablation_switches(tmp_path):
    t = TrainingSettings(with_prior_preservation=False, train_text_encoder=True, lora_rank=8)
    joined = " ".join(tl.build_args(tmp_path, tmp_path, tmp_path, "p", "vase", tmp_path, t, 100))
    assert "--with_prior_preservation" not in joined and "--train_text_encoder" in joined
    assert "--rank 8" in joined


def test_stage_instance_images_copies_only_pngs(tmp_path):
    src = tmp_path / "train"
    src.mkdir()
    Image.new("RGB", (4, 4)).save(src / "a.png")
    (src / "a.txt").write_text("a photo of sks vase")
    assert tl.stage_instance_images(src, tmp_path / "stage") == 1
    assert [p.name for p in (tmp_path / "stage").iterdir()] == ["a.png"]


def test_instance_prompt_uses_shared_caption(tmp_path):
    (tmp_path / "a.txt").write_text("a photo of sks vase on a white background")
    (tmp_path / "b.txt").write_text("a photo of sks vase on a white background")
    assert (
        tl.instance_prompt(tmp_path, "sks", "vase") == "a photo of sks vase on a white background"
    )
    (tmp_path / "b.txt").write_text("a photo of sks vase on a desk")
    assert tl.instance_prompt(tmp_path, "sks", "vase") == "a photo of sks vase"


# --- prompts / generation helpers ---------------------------------------------------
def test_eval_prompts_quick_and_full():
    quick, full = run.load_prompts(quick=True), run.load_prompts(quick=False)
    assert len(full["prompts"]) == 10 and len(quick["prompts"]) == 5
    assert len(quick["seeds"]) == 2 and len(full["seeds"]) == 4
    assert all("{subject}" in p["text"] for p in full["prompts"])


def test_subject_per_approach():
    info = {"class_noun": "vase", "description": "a teal vase"}
    assert run.subject_for("baseline", info, "sks") == "a teal vase"
    assert run.subject_for("A", info, "sks") == "sks vase"
    assert run.subject_for("B", info, "sks") == "a vase"
    assert run.subject_for("C", info, "sks") == "sks vase"


def test_eval_negative_prompt_excludes_people():
    assert "people" in run.load_prompts()["negative"]


# --- deploy gallery + demo helpers ---------------------------------------------------
def test_build_gallery_and_compare(tmp_path, monkeypatch):
    from src.deploy import space

    gen = tmp_path / "generated"
    for a in ("A", "C"):
        d = gen / a / "vase"
        d.mkdir(parents=True)
        for seed in (42, 43):
            Image.new("RGB", (32, 32)).save(d / f"diwali_s{seed}.png")
    holdout = tmp_path / "holdout"
    holdout.mkdir()
    Image.new("RGB", (32, 32)).save(holdout / "h.png")
    monkeypatch.setattr(space, "product_dirs", lambda name: {"holdout": holdout})
    n = space.build_gallery(tmp_path / "gallery", gen, size=16)
    assert n == 2  # one per approach (first seed only)
    assert sorted(p.name for p in (tmp_path / "gallery" / "vase").glob("*__*.jpg")) == [
        "A__diwali.jpg",
        "C__diwali.jpg",
    ]

    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("gradio_app", "app/gradio_app.py")
    app = importlib.util.module_from_spec(spec)
    sys.modules["gradio_app"] = app
    spec.loader.exec_module(app)
    monkeypatch.setattr(app, "GALLERY_DIR", tmp_path / "gallery")
    assert app.gallery_products() == ["vase"]
    assert app.gallery_prompts("vase") == ["diwali"]
    captions = [c for _, c in app.compare("vase", "diwali")]
    assert captions == ["Real product photo (holdout)", "A: DreamBooth LoRA", "C: Hybrid"]
