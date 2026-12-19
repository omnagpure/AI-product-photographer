"""Phase 8: build the gallery from generated images and deploy a free CPU Hugging Face Space.

`python -m src.deploy.space --user <hf-username>` (needs HF_TOKEN with write access)

1. build_gallery(): for each product/approach/prompt take the first seed, shrink to a
   512 px JPEG -> space/gallery/<product>/<approach>__<prompt>.jpg, plus real.jpg
   (a holdout photo) and results.md.
2. Upload app.py (= app/gradio_app.py), requirements.txt and the gallery to
   <user>/ai-product-photographer as a Gradio Space (CPU basic, free, always on).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image

from src.config import GENERATED_DIR, OUTPUT_DIR, REPORTS_DIR, ROOT_DIR, product_dirs

SPACE_REQUIREMENTS = "gradio==6.34.0\npillow==13.0.0\npyyaml==6.0.5\n"


def space_readme(user: str) -> str:
    return f"""---
title: AI Product Photographer
emoji: 📸
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: openrail++
---

Gallery of the AI Product Photographer project: SDXL + DreamBooth LoRA vs. cut-out
inpainting vs. hybrid (LoRA + ControlNet + paste-back). LoRAs: huggingface.co/{user}.
Product photos from Amazon Berkeley Objects (CC BY 4.0). All images are AI-generated.
"""


def build_gallery(out_dir: Path, generated: Path = GENERATED_DIR, size: int = 512) -> int:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    n = 0
    for approach_dir in sorted(p for p in generated.iterdir() if p.is_dir()):
        for product_dir in sorted(p for p in approach_dir.iterdir() if p.is_dir()):
            dest = out_dir / product_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            seen = set()
            for f in sorted(product_dir.glob("*_s*.png")):
                prompt_id = f.stem.rsplit("_s", 1)[0]
                if prompt_id in seen:  # first (lowest) seed only
                    continue
                seen.add(prompt_id)
                Image.open(f).convert("RGB").resize((size, size)).save(
                    dest / f"{approach_dir.name}__{prompt_id}.jpg", quality=85
                )
                n += 1
            holdout = sorted(product_dirs(product_dir.name)["holdout"].glob("*.png"))
            if holdout and not (dest / "real.jpg").exists():
                Image.open(holdout[0]).convert("RGB").resize((size, size)).save(
                    dest / "real.jpg", quality=85
                )
    if (REPORTS_DIR / "results.md").exists():
        shutil.copy(REPORTS_DIR / "results.md", out_dir / "results.md")
    return n


def deploy(user: str, space_name: str = "ai-product-photographer") -> str:
    from huggingface_hub import HfApi

    from src.config import get_hf_token

    build = OUTPUT_DIR / "space_build"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    n = build_gallery(build / "gallery")
    shutil.copy(ROOT_DIR / "app" / "gradio_app.py", build / "app.py")
    (build / "requirements.txt").write_text(SPACE_REQUIREMENTS)
    (build / "README.md").write_text(space_readme(user), encoding="utf-8")
    repo = f"{user}/{space_name}"
    api = HfApi(token=get_hf_token())
    api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(build))
    url = f"https://huggingface.co/spaces/{repo}"
    print(f"{n} gallery images uploaded -> {url}")
    return url


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="Hugging Face username")
    args = ap.parse_args()
    deploy(args.user)
