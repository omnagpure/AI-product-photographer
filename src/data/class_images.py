"""Step 4 of data prep: generate prior-preservation "class images" with plain SDXL.

DreamBooth fine-tuning on ~15 photos of *one* bottle can make the model forget
what bottles in general look like ("language drift": every "bottle" becomes
yours). Prior preservation trains on these generic "a photo of a bottle" images
at the same time, with a second loss term, so the class stays general while
"sks bottle" becomes the specific product.

One image per seed, saved as soon as it is made: if Colab disconnects, a re-run
skips what already exists and continues.
"""

from __future__ import annotations

import time
from pathlib import Path

from src.config import GenerationSettings, TrainingSettings


def class_prompt(class_noun: str) -> str:
    return f"a photo of a {class_noun}"


def generate_class_images(
    pipe,
    class_noun: str,
    out_dir: Path,
    num_images: int = 100,
    base_seed: int = 42,
    settings: GenerationSettings | None = None,
    device: str = "cuda",
    generate_fn=None,
) -> dict:
    """Generate `num_images` class images into out_dir/<class_noun>/ (resumable)."""
    from src.generate.pipeline import generate as default_generate

    generate_fn = generate_fn or default_generate
    settings = settings or GenerationSettings(
        num_inference_steps=TrainingSettings().class_image_steps
    )
    folder = Path(out_dir) / class_noun
    folder.mkdir(parents=True, exist_ok=True)
    prompt = class_prompt(class_noun)

    made, skipped, seconds = 0, 0, []
    start = time.perf_counter()
    for i in range(num_images):
        path = folder / f"{class_noun}_{i:04d}.png"
        if path.exists():
            skipped += 1
            continue
        # Seed per image (base_seed + i) -> every class image is reproducible on its own.
        s = GenerationSettings(**{**settings.__dict__, "seed": base_seed + i})
        result = generate_fn(pipe, prompt, s, num_images=1, device=device)
        result.images[0].save(path)
        seconds.append(result.seconds_per_image)
        made += 1
    return {
        "class_noun": class_noun,
        "prompt": prompt,
        "folder": str(folder),
        "generated": made,
        "skipped_existing": skipped,
        "total": made + skipped,
        "mean_seconds_per_image": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "wall_seconds": round(time.perf_counter() - start, 1),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI (GPU): python -m src.data.class_images --product bottle [--num 100]"""
    import argparse
    import json

    from src.config import CLASS_IMAGES_DIR, REPORTS_DIR, load_products
    from src.generate.pipeline import load_sdxl_pipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True)
    ap.add_argument("--num", type=int, default=TrainingSettings().num_class_images)
    args = ap.parse_args(argv)

    class_noun = load_products(include_benchmark=True)[args.product]["class_noun"]
    stats = generate_class_images(load_sdxl_pipeline(), class_noun, CLASS_IMAGES_DIR, args.num)
    out = REPORTS_DIR / "data" / f"class_images_{class_noun}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
