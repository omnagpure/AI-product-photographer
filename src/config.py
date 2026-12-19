"""Central configuration: paths, model IDs and default settings.

Every other module reads settings from here, so changing a model or a default
happens in one place. Secrets (the Hugging Face token) are never stored here:
they are read from the environment (.env locally, Colab secrets on Colab).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Repo root = two levels up from this file (src/config.py -> repo/).
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PRODUCTS_DIR = DATA_DIR / "products"
CLASS_IMAGES_DIR = DATA_DIR / "class_images"
PROMPTS_FILE = DATA_DIR / "prompts" / "eval_prompts.yaml"
REPORTS_DIR = ROOT_DIR / "reports"
GRIDS_DIR = REPORTS_DIR / "grids"

# Large outputs (LoRA weights, generated images) go OUTSIDE git. On Colab this is
# set to a Google Drive folder so work survives a disconnected session.
OUTPUT_DIR = Path(os.environ.get("APP_OUTPUT_DIR", ROOT_DIR / "outputs"))


def product_dirs(product: str) -> dict[str, Path]:
    """Return the standard sub-folders for one product (raw, cutout, train, holdout)."""
    base = PRODUCTS_DIR / product
    return {name: base / name for name in ("raw", "cutout", "train", "holdout")}


# ---------------------------------------------------------------------------
# Model IDs (licences recorded in docs/LICENSES.md)
# ---------------------------------------------------------------------------
SDXL_BASE_ID = "stabilityai/stable-diffusion-xl-base-1.0"
# The stock SDXL VAE overflows (NaN / black images) in fp16. This community VAE
# is fine-tuned to give the same outputs while staying finite in fp16.
SDXL_VAE_FP16_ID = "madebyollin/sdxl-vae-fp16-fix"
# Fallback if SDXL does not fit in Colab memory.
SD15_FALLBACK_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


# ---------------------------------------------------------------------------
# Default settings
# ---------------------------------------------------------------------------
DEFAULT_SEED = 42


@dataclass
class GenerationSettings:
    """Default text-to-image settings (roadmap: 30 steps, guidance 5-7, fixed seeds)."""

    num_inference_steps: int = 30
    guidance_scale: float = 6.0
    width: int = 1024
    height: int = 1024
    seed: int = DEFAULT_SEED
    negative_prompt: str = "blurry, low quality, distorted, watermark, text artifacts"


@dataclass
class TrainingSettings:
    """Starting DreamBooth-LoRA settings; tuned later in the Phase 3 ablation."""

    resolution: int = 1024
    lora_rank: int = 16
    learning_rate: float = 1e-4
    lr_scheduler: str = "constant"
    lr_warmup_steps: int = 0
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    steps_per_image: int = 100  # ~100 steps per training image
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True
    use_8bit_adam: bool = True
    with_prior_preservation: bool = True
    prior_loss_weight: float = 1.0
    num_class_images: int = 150
    train_text_encoder: bool = False
    seed: int = DEFAULT_SEED
    identifier_token: str = "sks"  # rare token that comes to mean "this product"
    extra: dict = field(default_factory=dict)


def get_hf_token() -> str | None:
    """Read the Hugging Face token from the environment (never hard-coded).

    Locally it comes from .env (loaded with python-dotenv if installed);
    on Colab the notebook copies it from Colab secrets into HF_TOKEN.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT_DIR / ".env")
    except ImportError:  # python-dotenv is optional
        pass
    return os.environ.get("HF_TOKEN") or None


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Fix every random number generator we use so runs are reproducible.

    torch is imported lazily so this works on CI machines without PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
