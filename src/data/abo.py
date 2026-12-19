"""Download product views from the Amazon Berkeley Objects (ABO) 360-degree spins.

ABO (CC BY 4.0, https://amazon-berkeley-objects.s3.amazonaws.com/index.html) has
turntable photos for ~8,200 products: 72 images, one every 5 degrees of rotation.
We take `num_views` evenly spaced views (optionally only within an angle range),
which stands in for "15-20 phone photos from different angles".

Only the selected images are downloaded (not the 100+ GB archive). Each product
folder gets SOURCE.md with the attribution CC BY 4.0 requires.

Run: python -m src.data.abo --product vase
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import urllib.request
from pathlib import Path

import numpy as np

ABO_BASE = "https://amazon-berkeley-objects.s3.amazonaws.com"
SPINS_CSV = f"{ABO_BASE}/spins/metadata/spins.csv.gz"
ATTRIBUTION = (
    "Amazon Berkeley Objects (ABO) dataset, Collins et al., CVPR 2022, "
    "https://amazon-berkeley-objects.s3.amazonaws.com/index.html, licensed CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/). Images were cropped/padded and resized."
)


def select_views(
    num_frames: int, num_views: int, arc_deg: tuple[float, float] | None = None
) -> list[int]:
    """Pick `num_views` evenly spaced frame indices from a spin of `num_frames` frames.

    Frame i is at azimuth i * 360/num_frames (frame 0 = front). With arc_deg
    (e.g. (-60, 60)) only views inside that range are used; negative angles wrap
    around (-60 deg = 300 deg).
    """
    step = 360 / num_frames
    if arc_deg is None:
        # Full circle: equal spacing, without repeating the start view at 360 degrees.
        k = min(num_views, num_frames)
        return sorted({int(i * num_frames / k) for i in range(k)})
    lo, hi = arc_deg
    candidates = [int(round(a / step)) % num_frames for a in np.arange(lo, hi + 1e-9, step)]
    if num_views >= len(candidates):
        return sorted(set(candidates))
    # Arc: include both ends of the range, evenly spaced in between.
    picks = np.linspace(0, len(candidates) - 1, num_views).round().astype(int)
    return sorted({candidates[i] for i in picks})


def load_spin_paths(spin_id: str, csv_path: Path | None = None) -> dict[int, str]:
    """Map frame index -> relative image path for one spin, from spins.csv.gz."""
    if csv_path is not None and csv_path.exists():
        data = csv_path.read_bytes()
    else:
        data = urllib.request.urlopen(SPINS_CSV, timeout=120).read()
        if csv_path is not None:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_path.write_bytes(data)
    rows = csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(data)), "utf-8"))
    return {int(r["azimuth"]): r["path"] for r in rows if r["spin_id"] == spin_id}


def write_source_file(folder: Path, product: str, info: dict, frames: list[int], n: int) -> None:
    angles = ", ".join(f"{f * 360 // n}" for f in frames)
    (folder / "SOURCE.md").write_text(
        f"# Source of `{product}` photos\n\n"
        f"- Dataset: {ATTRIBUTION}\n"
        f"- Product: {info.get('abo_item', '')}\n"
        f"- Spin id: `{info['abo_spin_id']}` ({n} frames)\n"
        f"- Views used (degrees): {angles}\n",
        encoding="utf-8",
    )


def download_product(product: str, info: dict, raw_dir: Path, cache_csv: Path | None = None):
    """Download the selected views of one ABO product into raw_dir."""
    paths = load_spin_paths(info["abo_spin_id"], cache_csv)
    if not paths:
        raise ValueError(f"spin {info['abo_spin_id']} not found in ABO metadata")
    n = len(paths)
    arc = tuple(info["arc_deg"]) if info.get("arc_deg") else None
    frames = select_views(n, info.get("num_views", 20), arc)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for f in frames:
        out = raw_dir / f"{product}_az{f * 360 // n:03d}.jpg"
        if not out.exists():  # resumable
            url = f"{ABO_BASE}/spins/original/{paths[f]}"
            out.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    write_source_file(raw_dir.parent, product, info, frames, n)
    return frames


def main(argv: list[str] | None = None) -> None:
    from src.config import DATA_DIR, load_products, product_dirs

    ap = argparse.ArgumentParser(description="Download ABO spin views for a product")
    ap.add_argument("--product", required=True)
    args = ap.parse_args(argv)
    info = load_products()[args.product]
    if info.get("source") != "abo":
        raise SystemExit(f"{args.product} is not an ABO product in data/products.yaml")
    raw = product_dirs(args.product)["raw"]
    frames = download_product(args.product, info, raw, DATA_DIR / "cache" / "abo_spins.csv.gz")
    print(f"{args.product}: {len(frames)} views -> {raw}")


if __name__ == "__main__":
    main()
