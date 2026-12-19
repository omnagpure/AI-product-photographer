"""Generate the evaluation set: baseline + approaches A/B/C x products x prompts x seeds.

`make generate PRODUCT=vase` / `python -m src.generate.run --product vase --quick`

Output: GENERATED_DIR/<approach>/<product>/<prompt_id>_s<seed>.png (watermarked, with
AI metadata) and one manifest.jsonl line per image with prompt, seed, settings and
seconds per image. Resumable: images that already exist are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from PIL import Image

from src.config import (
    GENERATED_DIR,
    LORA_DIR,
    PROMPTS_FILE,
    GenerationSettings,
    TrainingSettings,
    load_products,
    product_dirs,
)

APPROACHES = ("baseline", "A", "B", "C")


def load_prompts(path: Path = PROMPTS_FILE, quick: bool = False) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    prompts = [p for p in cfg["prompts"] if p.get("quick") or not quick]
    seeds = cfg["quick_seeds"] if quick else cfg["seeds"]
    return {"prompts": prompts, "seeds": seeds, "negative": cfg["negative"]}


def subject_for(approach: str, info: dict, token: str) -> str:
    """How the product is named in the prompt for each approach (see eval_prompts.yaml)."""
    if approach == "baseline":
        return info["description"]
    if approach == "B":
        return f"a {info['class_noun']}"
    return f"{token} {info['class_noun']}"


def pick_cutout(product: str) -> Image.Image:
    """Front-most training view's cut-out (first file = smallest azimuth)."""
    d = product_dirs(product)
    names = sorted(p.name for p in d["train"].glob("*.png"))
    if not names:
        raise FileNotFoundError(f"no training images for {product}: run make prepare first")
    return Image.open(d["cutout"] / names[0])


def lora_source(product: str, hf_user: str | None = None) -> str:
    """Local LoRA folder if trained here, else the Hub repo id."""
    local = LORA_DIR / product
    if (local / "pytorch_lora_weights.safetensors").exists():
        return str(local)
    if hf_user:
        from src.config import HF_LORA_REPO_TEMPLATE

        return HF_LORA_REPO_TEMPLATE.format(user=hf_user, product=product)
    raise FileNotFoundError(f"no LoRA for {product} in {local}; train it or pass --hf-user")


def output_path(approach: str, product: str, prompt_id: str, seed: int) -> Path:
    return GENERATED_DIR / approach / product / f"{prompt_id}_s{seed}.png"


def generate_all(
    products: list[str],
    approaches=APPROACHES,
    quick: bool = True,
    hf_user: str | None = None,
    engine=None,
    prompts_file: Path = PROMPTS_FILE,
) -> list[dict]:
    from src.generate.dreambooth import generate_baseline, generate_dreambooth
    from src.generate.engine import Engine
    from src.generate.hybrid import generate_hybrid
    from src.generate.inpaint import generate_inpaint
    from src.generate.postprocess import finalize, save_with_metadata

    engine = engine or Engine()
    cfg = load_prompts(prompts_file, quick=quick)
    all_info = load_products(include_benchmark=True)
    token = TrainingSettings().identifier_token
    settings = GenerationSettings()
    records = []
    for product in products:
        info = all_info[product]
        cutout = pick_cutout(product) if {"B", "C"} & set(approaches) else None
        lora = lora_source(product, hf_user) if {"A", "C"} & set(approaches) else None
        for approach in approaches:
            for p in cfg["prompts"]:
                todo = [
                    s
                    for s in cfg["seeds"]
                    if not output_path(approach, product, p["id"], s).exists()
                ]
                if not todo:
                    continue
                prompt = p["text"].format(subject=subject_for(approach, info, token))
                neg = cfg["negative"]
                if approach == "baseline":
                    out = generate_baseline(engine, prompt, todo, neg, settings)
                elif approach == "A":
                    out = generate_dreambooth(engine, product, lora, prompt, todo, neg, settings)
                elif approach == "B":
                    out = generate_inpaint(engine, cutout, prompt, todo, neg, settings)
                else:
                    out = generate_hybrid(
                        engine, product, lora, cutout, prompt, todo, neg, settings
                    )
                for img, seed in zip(out.images, out.seeds, strict=True):
                    path = output_path(approach, product, p["id"], seed)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    rec = {
                        "approach": approach,
                        "product": product,
                        "prompt_id": p["id"],
                        "prompt": prompt,
                        "seed": seed,
                        "seconds_per_image": out.seconds_per_image,
                        "steps": settings.num_inference_steps,
                        "guidance": settings.guidance_scale,
                        **out.extra,
                    }
                    save_with_metadata(finalize(img), path, {"seed": seed, "prompt": prompt})
                    with open(GENERATED_DIR / "manifest.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    records.append(rec)
                print(f"{approach:8s} {product:10s} {p['id']:15s} {out.seconds_per_image}s/img")
    return records


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate baseline + A/B/C evaluation images")
    ap.add_argument("--product", default="all")
    ap.add_argument("--approaches", default=",".join(APPROACHES))
    ap.add_argument("--full", action="store_true", help="all 10 prompts x 4 seeds (slow)")
    ap.add_argument("--hf-user", default=None, help="load LoRAs from the Hub")
    ap.add_argument(
        "--benchmark",
        action="store_true",
        help="DreamBooth benchmark: db_* subjects, the paper's prompts, approach A",
    )
    args = ap.parse_args(argv)
    if args.benchmark:
        from src.config import BENCHMARK_PROMPTS_FILE

        bench = [k for k in load_products(include_benchmark=True) if k.startswith("db_")]
        products = bench if args.product == "all" else [args.product]
        generate_all(
            products,
            ["A"],
            quick=not args.full,
            hf_user=args.hf_user,
            prompts_file=BENCHMARK_PROMPTS_FILE,
        )
        return
    products = list(load_products()) if args.product == "all" else [args.product]
    generate_all(products, args.approaches.split(","), quick=not args.full, hf_user=args.hf_user)


if __name__ == "__main__":
    main()
