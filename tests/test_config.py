"""Tests for src/config.py: paths, defaults, secrets handling and seeding."""

import random
import re

import numpy as np

from src import config


def test_root_dir_contains_src():
    assert (config.ROOT_DIR / "src" / "config.py").exists()


def test_product_dirs_has_four_standard_folders():
    dirs = config.product_dirs("bottle")
    assert set(dirs) == {"raw", "cutout", "train", "holdout"}
    assert all(p.parent.name == "bottle" for p in dirs.values())


def test_generation_defaults_match_roadmap():
    s = config.GenerationSettings()
    assert s.num_inference_steps == 30
    assert 5 <= s.guidance_scale <= 7
    assert (s.width, s.height) == (1024, 1024)
    assert s.seed == 42


def test_training_defaults_fit_a_t4():
    t = config.TrainingSettings()
    assert t.train_batch_size == 1
    assert t.mixed_precision == "fp16"
    assert t.gradient_checkpointing and t.use_8bit_adam
    assert t.lora_rank == 16
    assert t.identifier_token == "sks"


def test_hf_token_comes_from_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_value")
    assert config.get_hf_token() == "hf_test_value"


def test_hf_token_missing_returns_none(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(config, "ROOT_DIR", config.ROOT_DIR / "does-not-exist")
    assert config.get_hf_token() is None


def test_no_token_is_hard_coded_in_source():
    # Real Hugging Face tokens look like "hf_" + 30+ letters/digits.
    token_pattern = re.compile(r"hf_[A-Za-z0-9]{30,}")
    for folder in ("src", "app", "notebooks"):
        for path in (config.ROOT_DIR / folder).rglob("*"):
            if path.suffix not in {".py", ".ipynb"}:
                continue
            assert not token_pattern.search(path.read_text(encoding="utf-8")), path


def test_seed_everything_makes_random_reproducible():
    config.seed_everything(123)
    a = (random.random(), np.random.rand())
    config.seed_everything(123)
    b = (random.random(), np.random.rand())
    assert a == b


def test_different_seeds_give_different_numbers():
    config.seed_everything(1)
    a = np.random.rand()
    config.seed_everything(2)
    assert np.random.rand() != a
