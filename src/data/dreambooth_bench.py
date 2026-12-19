"""Download Google DreamBooth benchmark subjects (github.com/google/dreambooth).

Each subject folder has 4-6 photos. We download them into data/products/<key>/raw/
and write SOURCE.md with the attribution (repo CC-BY-4.0; photos from Unsplash or
taken by the authors, see dataset/references_and_licenses.txt).

Run: python -m src.data.dreambooth_bench --product db_can
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

API = "https://api.github.com/repos/google/dreambooth/contents/dataset/{subject}"
RAW = "https://raw.githubusercontent.com/google/dreambooth/main/dataset/{subject}/{name}"
ATTRIBUTION = (
    'Google DreamBooth dataset (Ruiz et al., "DreamBooth: Fine Tuning Text-to-Image Diffusion '
    'Models for Subject-Driven Generation", CVPR 2023), https://github.com/google/dreambooth, '
    "repo licence CC-BY-4.0; image sources and licences in dataset/references_and_licenses.txt."
)


def list_subject_files(subject: str) -> list[str]:
    with urllib.request.urlopen(API.format(subject=subject), timeout=60) as r:
        entries = json.load(r)
    return sorted(
        e["name"] for e in entries if e["name"].lower().endswith((".jpg", ".jpeg", ".png"))
    )


def download_subject(
    key: str, subject: str, raw_dir: Path, names: list[str] | None = None
) -> list[str]:
    names = names if names is not None else list_subject_files(subject)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for n in names:
        out = raw_dir / f"{key}_{n}"
        if not out.exists():
            out.write_bytes(
                urllib.request.urlopen(RAW.format(subject=subject, name=n), timeout=60).read()
            )
    (raw_dir.parent / "SOURCE.md").write_text(
        f"# Source of `{key}` photos\n\n- Dataset: {ATTRIBUTION}\n- Subject: `{subject}`\n"
        f"- Files: {', '.join(names)}\n",
        encoding="utf-8",
    )
    return names


def main(argv: list[str] | None = None) -> None:
    from src.config import load_products, product_dirs

    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True)
    args = ap.parse_args(argv)
    info = load_products(include_benchmark=True)[args.product]
    names = download_subject(args.product, info["db_subject"], product_dirs(args.product)["raw"])
    print(f"{args.product}: {len(names)} photos")


if __name__ == "__main__":
    main()
