"""Run the whole Phase 1 data prep for one product (`make prepare PRODUCT=bottle`).

raw/ --preprocess--> train/ + holdout/ --remove_bg--> cutout/ --caption--> train/*.txt

Writes reports/data/<product>.json with every count and score, which the data
card and NOTES are built from (real numbers only).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from src.config import (
    CAPTION_MODEL_ID,
    REMBG_MODEL,
    REPORTS_DIR,
    DataPrepSettings,
    TrainingSettings,
    load_products,
    product_dirs,
)
from src.data.caption import caption_folder, make_blip_captioner, validate_captions
from src.data.preprocess import preprocess_product
from src.data.remove_bg import make_rembg_segmenter, remove_bg_folder


def prepare_product(
    product: str,
    class_noun: str,
    products_dir: Path | None = None,
    settings: DataPrepSettings | None = None,
    token: str | None = None,
    segmenter=None,
    captioner=None,
    skip_bg: bool = False,
    skip_caption: bool = False,
    overwrite_captions: bool = False,
    caption_scene: str | None = None,
    reports_dir: Path = REPORTS_DIR / "data",
) -> dict:
    """Run every step; segmenter/captioner can be injected (tests use fakes)."""
    settings = settings or DataPrepSettings()
    token = token or TrainingSettings().identifier_token
    dirs = product_dirs(product, products_dir)
    if not dirs["raw"].exists():
        raise FileNotFoundError(f"Put the phone photos in {dirs['raw']}")

    pre = preprocess_product(
        dirs["raw"],
        dirs["train"],
        dirs["holdout"],
        size=settings.size,
        blur_threshold=settings.blur_threshold,
        blur_relative=settings.blur_relative,
        blur_check_size=settings.blur_check_size,
        dedupe_max_distance=settings.dedupe_max_distance,
        num_holdout=settings.num_holdout,
        seed=settings.seed,
        crop_mode=settings.crop_mode,
    )
    report: dict = {
        "product": product,
        "class_noun": class_noun,
        "identifier": f"{token} {class_noun}",
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": asdict(settings),
        "preprocess": asdict(pre),
    }

    if not skip_bg:
        segmenter = segmenter or make_rembg_segmenter(REMBG_MODEL)
        report["cutout_mask_coverage"] = remove_bg_folder(
            [dirs["train"], dirs["holdout"]], dirs["cutout"], segmenter
        )
        report["bg_model"] = REMBG_MODEL

    if not skip_caption:
        captioner = captioner or make_blip_captioner(CAPTION_MODEL_ID)
        report["captions"] = caption_folder(
            dirs["train"],
            captioner,
            token,
            class_noun,
            overwrite=overwrite_captions,
            scene=caption_scene,
        )
        report["caption_scene_override"] = caption_scene
        report["caption_model"] = CAPTION_MODEL_ID
    report["caption_problems"] = validate_captions(dirs["train"], token)

    n_train = len(pre.train)
    report["checks"] = {
        "train_images": n_train,
        "holdout_images": len(pre.holdout),
        "enough_train_images": n_train >= settings.min_train_images,
        "all_captioned": not report["caption_problems"],
        "has_cutouts": not skip_bg,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{product}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def summarize(report: dict) -> str:
    pre, c = report["preprocess"], report["checks"]
    lines = [
        f"Product: {report['product']}  ({report['identifier']})",
        f"  raw photos:       {pre['raw_count']}",
        f"  blurry dropped:   {len(pre['blurry'])} {sorted(pre['blurry'])}",
        f"  duplicates:       {len(pre['duplicates'])} {pre['duplicates']}",
        f"  train / holdout:  {c['train_images']} / {c['holdout_images']}",
        f"  12+ train images: {'YES' if c['enough_train_images'] else 'NO - take more photos'}",
        f"  captions OK:      {'YES' if c['all_captioned'] else report['caption_problems']}",
    ]
    if "cutout_mask_coverage" in report:
        cov = report["cutout_mask_coverage"]
        odd = {k: v for k, v in cov.items() if v < 0.03 or v > 0.9}
        lines.append(f"  cut-outs:         {len(cov)}  suspicious masks: {odd or 'none'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase 1 data prep for one product")
    ap.add_argument("--product", required=True)
    ap.add_argument("--skip-bg", action="store_true")
    ap.add_argument("--skip-caption", action="store_true")
    ap.add_argument("--overwrite-captions", action="store_true", help="discards hand edits")
    ap.add_argument("--blur-threshold", type=float, default=DataPrepSettings.blur_threshold)
    args = ap.parse_args(argv)

    products = load_products(include_benchmark=True)
    if args.product not in products:
        raise SystemExit(f"'{args.product}' is not in data/products.yaml or data/benchmark.yaml")
    info = products[args.product]
    raw = product_dirs(args.product)["raw"]
    if info.get("source") == "abo" and not raw.exists():
        from src.config import DATA_DIR
        from src.data.abo import download_product

        frames = download_product(args.product, info, raw, DATA_DIR / "cache" / "abo_spins.csv.gz")
        print(f"downloaded {len(frames)} ABO views -> {raw}")
    if info.get("source") == "dreambooth" and not raw.exists():
        from src.data.dreambooth_bench import download_subject

        names = download_subject(args.product, info["db_subject"], raw)
        print(f"downloaded {len(names)} DreamBooth benchmark photos -> {raw}")
    report = prepare_product(
        args.product,
        products[args.product]["class_noun"],
        settings=DataPrepSettings(
            blur_threshold=args.blur_threshold,
            crop_mode=info.get("crop_mode", "center"),
            num_holdout=info.get("num_holdout", 3),
            min_train_images=info.get("min_train_images", 12),
        ),
        skip_bg=args.skip_bg,
        skip_caption=args.skip_caption,
        overwrite_captions=args.overwrite_captions,
        caption_scene=info.get("caption_scene"),
    )
    print(summarize(report))


if __name__ == "__main__":
    main()
