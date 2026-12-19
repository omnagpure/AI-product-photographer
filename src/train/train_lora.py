"""Phase 3: DreamBooth + LoRA training for one product, wrapped with MLflow logging.

Wraps the official diffusers script `train_dreambooth_lora_sdxl.py`, downloaded at
the tag matching our pinned diffusers version (v0.43.0) so arguments always match.

What the training does (one step):
1. Encode a product photo to latents with the VAE; add random noise at a random
   timestep t.
2. The UNet (with small trainable LoRA matrices) predicts that noise, conditioned on
   the caption "a photo of sks vase on a white background".
3. Loss = MSE(predicted noise, true noise). With prior preservation a class image
   ("a photo of a vase") is in the same batch and its loss is added, so the model
   keeps knowing ordinary vases while "sks vase" becomes ours.
Only the LoRA matrices (rank r: W + B·A with A: r x d, B: d x r) are trained; the
~2.6 B base weights stay frozen -> a few MB of trainable weights, fits on a T4.

Run: python -m src.train.train_lora --product vase [--steps 500 --rank 16 --no-prior]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from src.config import (
    CLASS_IMAGES_DIR,
    LORA_DIR,
    OUTPUT_DIR,
    SDXL_BASE_ID,
    SDXL_VAE_FP16_ID,
    TrainingSettings,
    load_products,
    product_dirs,
)

DIFFUSERS_TAG = "v0.43.0"
SCRIPT_URL = (
    f"https://raw.githubusercontent.com/huggingface/diffusers/{DIFFUSERS_TAG}"
    "/examples/dreambooth/train_dreambooth_lora_sdxl.py"
)


def get_training_script(cache_dir: Path = OUTPUT_DIR / "cache") -> Path:
    path = cache_dir / f"train_dreambooth_lora_sdxl_{DIFFUSERS_TAG}.py"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(SCRIPT_URL, timeout=120).read())
    return path


def stage_instance_images(train_dir: Path, stage_dir: Path) -> int:
    """Copy only the PNGs: the script opens *every* file in the folder as an image,
    so the caption .txt files must not be there."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    pngs = sorted(Path(train_dir).glob("*.png"))
    for p in pngs:
        shutil.copy(p, stage_dir / p.name)
    return len(pngs)


def instance_prompt(train_dir: Path, token: str, class_noun: str) -> str:
    """All captions of a product are identical here (fixed studio scene); use that
    caption, else fall back to the plain identifier prompt."""
    caps = {p.read_text(encoding="utf-8").strip() for p in Path(train_dir).glob("*.txt")}
    return caps.pop() if len(caps) == 1 else f"a photo of {token} {class_noun}"


def build_args(
    script: Path,
    instance_dir: Path,
    output_dir: Path,
    prompt: str,
    class_noun: str,
    class_dir: Path,
    t: TrainingSettings,
    max_steps: int,
    checkpoint_every: int = 100,
    validation_prompt: str | None = None,
) -> list[str]:
    """Command line for `accelerate launch` (pure function -> unit-testable)."""
    args = [
        sys.executable, "-m", "accelerate.commands.launch", "--mixed_precision", t.mixed_precision,
        str(script),
        "--pretrained_model_name_or_path", SDXL_BASE_ID,
        "--pretrained_vae_model_name_or_path", SDXL_VAE_FP16_ID,
        "--instance_data_dir", str(instance_dir),
        "--instance_prompt", prompt,
        "--output_dir", str(output_dir),
        "--resolution", str(t.resolution),
        "--train_batch_size", str(t.train_batch_size),
        "--gradient_accumulation_steps", str(t.gradient_accumulation_steps),
        "--learning_rate", str(t.learning_rate),
        "--lr_scheduler", t.lr_scheduler,
        "--lr_warmup_steps", str(t.lr_warmup_steps),
        "--max_train_steps", str(max_steps),
        "--rank", str(t.lora_rank),
        "--mixed_precision", t.mixed_precision,
        "--seed", str(t.seed),
        "--checkpointing_steps", str(checkpoint_every),
        "--checkpoints_total_limit", "2",
        "--resume_from_checkpoint", "latest",
        "--report_to", "tensorboard",
    ]  # fmt: skip
    if t.gradient_checkpointing:
        args.append("--gradient_checkpointing")
    if t.use_8bit_adam:
        args.append("--use_8bit_adam")
    if t.train_text_encoder:
        args.append("--train_text_encoder")
    if t.with_prior_preservation:
        args += [
            "--with_prior_preservation",
            "--prior_loss_weight", str(t.prior_loss_weight),
            "--class_data_dir", str(class_dir),
            "--class_prompt", f"a photo of a {class_noun}",
            "--num_class_images", str(t.num_class_images),
        ]  # fmt: skip
    if validation_prompt:
        args += ["--validation_prompt", validation_prompt, "--num_validation_images", "2"]
    return args


def train_product(
    product: str, t: TrainingSettings, max_steps: int, run_name: str | None = None
) -> dict:
    info = load_products(include_benchmark=True)[product]
    dirs = product_dirs(product)
    run_name = run_name or f"{product}_r{t.lora_rank}_s{max_steps}" + (
        "_prior" if t.with_prior_preservation else "_noprior"
    ) + ("_te" if t.train_text_encoder else "")
    out_dir = (
        LORA_DIR / product
        if run_name.startswith(product + "_final")
        else (OUTPUT_DIR / "runs" / run_name)
    )
    stage = OUTPUT_DIR / "staging" / product
    n = stage_instance_images(dirs["train"], stage)
    prompt = instance_prompt(dirs["train"], t.identifier_token, info["class_noun"])
    cmd = build_args(
        get_training_script(), stage, out_dir, prompt, info["class_noun"],
        CLASS_IMAGES_DIR / info["class_noun"], t, max_steps,
    )  # fmt: skip

    import mlflow

    mlflow.set_tracking_uri(f"file:{OUTPUT_DIR / 'mlruns'}")
    mlflow.set_experiment("dreambooth-lora")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**{k: v for k, v in vars(t).items() if k != "extra"},
                           "product": product, "max_train_steps": max_steps,
                           "instance_images": n, "instance_prompt": prompt})  # fmt: skip
        start = time.perf_counter()
        subprocess.run(cmd, check=True)
        minutes = round((time.perf_counter() - start) / 60, 1)
        mlflow.log_metric("train_minutes", minutes)
        mlflow.log_param("output_dir", str(out_dir))
    result = {"product": product, "run_name": run_name, "output_dir": str(out_dir),
              "train_minutes": minutes, "max_train_steps": max_steps}  # fmt: skip
    (out_dir / "run_info.json").write_text(json.dumps(result, indent=2))
    return result


def push_lora_to_hub(product: str, folder: Path, user: str) -> str:
    """Upload a trained LoRA + model card to the Hugging Face Hub (needs write token)."""
    from huggingface_hub import HfApi

    from src.config import HF_LORA_REPO_TEMPLATE, get_hf_token

    repo = HF_LORA_REPO_TEMPLATE.format(user=user, product=product)
    api = HfApi(token=get_hf_token())
    api.create_repo(repo, exist_ok=True)
    info = load_products(include_benchmark=True)[product]
    card = folder / "README.md"
    card.write_text(
        f"---\nbase_model: {SDXL_BASE_ID}\nlicense: openrail++\ntags: [lora, dreambooth, sdxl]\n"
        f"instance_prompt: a photo of sks {info['class_noun']}\n---\n\n"
        f"# DreamBooth LoRA: {info['description']}\n\n"
        f"Trigger: `sks {info['class_noun']}`. Trained on 360-degree photos from the Amazon "
        "Berkeley Objects dataset (CC BY 4.0). Part of the ai-product-photographer project. "
        "Outputs are AI-generated and may not match the real product exactly.\n",
        encoding="utf-8",
    )
    api.upload_folder(repo_id=repo, folder_path=str(folder),
                      allow_patterns=["*.safetensors", "README.md", "run_info.json"])  # fmt: skip
    return repo


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="DreamBooth LoRA training for one product")
    ap.add_argument("--product", required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--rank", type=int, default=TrainingSettings.lora_rank)
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--train-text-encoder", action="store_true")
    ap.add_argument("--final", action="store_true", help="save to LORA_DIR/<product>")
    args = ap.parse_args(argv)
    t = TrainingSettings(
        lora_rank=args.rank,
        with_prior_preservation=not args.no_prior,
        train_text_encoder=args.train_text_encoder,
    )
    name = f"{args.product}_final" if args.final else None
    print(json.dumps(train_product(args.product, t, args.steps, name), indent=2))


if __name__ == "__main__":
    main()
