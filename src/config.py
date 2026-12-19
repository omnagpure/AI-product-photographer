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
# Photos are git-ignored, so on Colab they live on Google Drive: the notebook
# points APP_PRODUCTS_DIR / APP_CLASS_IMAGES_DIR there.
PRODUCTS_DIR = Path(os.environ.get("APP_PRODUCTS_DIR", DATA_DIR / "products"))
CLASS_IMAGES_DIR = Path(os.environ.get("APP_CLASS_IMAGES_DIR", DATA_DIR / "class_images"))
PRODUCTS_FILE = DATA_DIR / "products.yaml"  # product name -> class noun + description
BENCHMARK_FILE = DATA_DIR / "benchmark.yaml"  # DreamBooth benchmark subjects (db_*)
BENCHMARK_PROMPTS_FILE = DATA_DIR / "prompts" / "dreambooth_benchmark.yaml"
PROMPTS_FILE = DATA_DIR / "prompts" / "eval_prompts.yaml"
REPORTS_DIR = ROOT_DIR / "reports"
GRIDS_DIR = REPORTS_DIR / "grids"

# Large outputs (LoRA weights, generated images) go OUTSIDE git. On Colab this is
# set to a Google Drive folder so work survives a disconnected session.
OUTPUT_DIR = Path(os.environ.get("APP_OUTPUT_DIR", ROOT_DIR / "outputs"))


def product_dirs(product: str, products_dir: Path | None = None) -> dict[str, Path]:
    """Return the standard sub-folders for one product (raw, cutout, train, holdout).

    `products_dir` defaults to PRODUCTS_DIR at call time (so env changes are honoured).
    """
    base = Path(products_dir or os.environ.get("APP_PRODUCTS_DIR", PRODUCTS_DIR)) / product
    return {name: base / name for name in ("raw", "cutout", "train", "holdout")}


def load_products(path: Path = PRODUCTS_FILE, include_benchmark: bool = False) -> dict[str, dict]:
    """Read data/products.yaml: {name: {class_noun, description, difficulty}}.

    include_benchmark=True also adds the DreamBooth benchmark subjects (db_*), so a
    command given an explicit `--product db_can` finds it, while loops over "all
    products" (notebooks, API, demo) only see the main products.
    """
    import yaml

    with open(path, encoding="utf-8") as f:
        products = yaml.safe_load(f)["products"]
    if include_benchmark and BENCHMARK_FILE.exists():
        with open(BENCHMARK_FILE, encoding="utf-8") as f:
            products.update(yaml.safe_load(f)["products"])
    return products


# ---------------------------------------------------------------------------
# Model IDs (licences recorded in docs/LICENSES.md)
# ---------------------------------------------------------------------------
SDXL_BASE_ID = "stabilityai/stable-diffusion-xl-base-1.0"
# The stock SDXL VAE overflows (NaN / black images) in fp16. This community VAE
# is fine-tuned to give the same outputs while staying finite in fp16.
SDXL_VAE_FP16_ID = "madebyollin/sdxl-vae-fp16-fix"
# Fallback if SDXL does not fit in Colab memory.
SD15_FALLBACK_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


# Approach C layout control (Phase 4): ControlNet trained on Canny edges for SDXL.
CONTROLNET_CANNY_ID = "diffusers/controlnet-canny-sdxl-1.0"
# Evaluation models (Phase 5).
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
DINO_MODEL_ID = "facebook/dinov2-small"

# Hugging Face Hub repo for LoRA weights: <HF_USER>/ai-product-photographer-<product>-lora
HF_LORA_REPO_TEMPLATE = "{user}/ai-product-photographer-{product}-lora"
LORA_DIR = OUTPUT_DIR / "loras"  # <product>/pytorch_lora_weights.safetensors
GENERATED_DIR = OUTPUT_DIR / "generated"  # <approach>/<product>/<prompt>_<seed>.png

# Captioning model (Phase 1). BLIP is built into transformers (no remote code).
CAPTION_MODEL_ID = "Salesforce/blip-image-captioning-base"
# rembg model name: U^2-Net, general purpose salient-object segmentation.
REMBG_MODEL = "u2net"


@dataclass
class DataPrepSettings:
    """Phase 1 data preparation settings."""

    size: int = 1024  # SDXL native resolution
    blur_threshold: float = 10.0  # absolute floor: variance of Laplacian below this = blurry
    blur_relative: float = 0.5  # ...or below 0.5 x the product's median sharpness
    blur_check_size: int = 512  # measure blur at a fixed size so the threshold is comparable
    dedupe_max_distance: int = 10  # of 256 dHash bits; measured: dup ~1, new view 43+
    num_holdout: int = 3
    seed: int = 42
    min_train_images: int = 12
    crop_mode: str = "center"  # "pad" for studio shots (products.yaml crop_mode)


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
    gradient_accumulation_steps: int = 1  # roadmap: 4; 1 = 4x fewer passes per step (time budget)
    steps_per_image: int = 100  # ~100 steps per training image
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True
    use_8bit_adam: bool = True
    with_prior_preservation: bool = True
    prior_loss_weight: float = 1.0
    # Roadmap: 100-200. Cut to 50 at 20 steps (~19 s each, ~16 min per class) for time limits.
    num_class_images: int = 50
    class_image_steps: int = 20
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


def setup_mlflow(experiment: str):
    """Point MLflow at OUTPUT_DIR/mlruns (on Google Drive in Colab) and select an experiment.

    MLflow >= 3.x refuses the folder ("file:") store unless MLFLOW_ALLOW_FILE_STORE=true: it
    still works but gets no new features. We keep it on purpose: the recommended SQLite
    database can hit "database is locked" errors on Google Drive's network filesystem, and a
    plain folder survives Colab disconnects. Used by training and evaluation.
    """
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    mlflow.set_tracking_uri(f"file:{OUTPUT_DIR / 'mlruns'}")
    mlflow.set_experiment(experiment)
    return mlflow
