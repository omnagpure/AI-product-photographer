"""Step 1 of data prep: load phone photos, drop blurry and duplicate shots,
centre-crop to 1024x1024 and split off a holdout set.

Only PIL + numpy are used here, so all of it runs (and is tested) on CPU.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

# iPhones save HEIC. pillow-heif teaches PIL to open it (optional dependency).
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def list_images(folder: Path) -> list[Path]:
    """All image files in a folder, sorted by name (sorted = reproducible order)."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_image(path: Path) -> Image.Image:
    """Open an image upright and in RGB.

    Phones store rotation in EXIF instead of rotating pixels; exif_transpose
    applies it so portrait photos are not sideways.
    """
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


# ---------------------------------------------------------------------------
# Resize + crop
# ---------------------------------------------------------------------------
def center_crop_resize(img: Image.Image, size: int = 1024) -> Image.Image:
    """Crop the largest centred square, then resize to size x size.

    Square because SDXL trains best at its native 1024x1024. Products are usually
    centred in phone photos, so a centre crop keeps them. LANCZOS = sharp downscale.
    """
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    return img.resize((size, size), Image.LANCZOS)


def border_color(img: Image.Image) -> tuple[int, int, int]:
    """Median colour of the outermost pixel ring = the studio background colour."""
    a = np.asarray(img.convert("RGB"))
    ring = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(v) for v in np.median(ring, axis=0))


def pad_to_square_resize(img: Image.Image, size: int = 1024) -> Image.Image:
    """Pad the short side with the background colour, then resize to size x size.

    For studio shots of tall/wide products (e.g. a 473x758 vase) a centre crop
    would cut off the top and bottom; padding keeps the whole product.
    """
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), border_color(img))
    canvas.paste(img.convert("RGB"), ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.LANCZOS)


def to_square(img: Image.Image, size: int = 1024, mode: str = "center") -> Image.Image:
    if mode == "center":
        return center_crop_resize(img, size)
    if mode == "pad":
        return pad_to_square_resize(img, size)
    raise ValueError(f"crop mode must be 'center' or 'pad', got {mode!r}")


# ---------------------------------------------------------------------------
# Blur check: variance of the Laplacian
# ---------------------------------------------------------------------------
def _to_gray_array(img: Image.Image, size: int | None = None) -> np.ndarray:
    gray = img.convert("L")
    if size is not None:
        gray = gray.resize((size, size), Image.BILINEAR)
    return np.asarray(gray, dtype=np.float64)


def laplacian_variance(img: Image.Image, size: int = 512) -> float:
    """Sharpness score: variance of the Laplacian (second derivative) of the image.

    The Laplacian kernel [[0,1,0],[1,-4,1],[0,1,0]] responds to edges. A sharp
    photo has many strong edges -> large, varied response -> high variance.
    Blur smooths edges away -> low variance. Measured at a fixed size so one
    threshold works for photos from different phones.
    """
    g = _to_gray_array(img, size)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def blur_cutoff(scores: list[float], floor: float = 10.0, relative: float = 0.5) -> float:
    """Sharpness below which a photo counts as blurry: `relative` x the set's median,
    but never below an absolute `floor` (almost no edges at all = always blurry)."""
    return max(floor, relative * float(np.median(scores))) if scores else floor


def is_blurry(img: Image.Image, threshold: float = 10.0, size: int = 512) -> bool:
    return laplacian_variance(img, size) < threshold


# ---------------------------------------------------------------------------
# Near-duplicate removal: difference hash (dHash)
# ---------------------------------------------------------------------------
def product_bbox_crop(img: Image.Image, tol: int = 30) -> Image.Image:
    """Crop to the pixels that differ from the background (border) colour.

    On studio shots most of the frame is plain background; hashing only the
    product makes the hash describe the product, not the empty space around it.
    Phone photos with busy backgrounds simply keep (almost) the whole frame.
    """
    a = np.asarray(img.convert("RGB")).astype(np.int32)
    fg = np.abs(a - np.array(border_color(img))).sum(axis=2) > tol
    ys, xs = np.where(fg)
    if len(xs) == 0:
        return img
    return img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def dhash(img: Image.Image, hash_size: int = 16) -> int:
    """Perceptual hash (hash_size^2 bits): shrink to (hash_size+1) x hash_size grey,
    compare each pixel with its right neighbour (brighter? 1 : 0). Near-identical
    photos give hashes that differ in only a few bits, even after small changes in
    exposure or compression.

    16x16 = 256 bits, not the classic 8x8: measured on the ABO vase, 8x8 could not
    tell 18-degree-apart views of a round vase from duplicates (0-6 bits apart),
    while 16x16 on the product area gives 43-54 bits apart vs 1 bit for a true
    duplicate.
    """
    g = _to_gray_array(img.resize((hash_size + 1, hash_size), Image.BILINEAR))
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    """Number of differing bits between two hashes."""
    return bin(a ^ b).count("1")


def find_duplicates(hashes: list[int], max_distance: int = 10) -> set[int]:
    """Indices to drop: any image within max_distance bits of an earlier kept image."""
    drop: set[int] = set()
    for i in range(len(hashes)):
        if i in drop:
            continue
        for j in range(i + 1, len(hashes)):
            if j not in drop and hamming(hashes[i], hashes[j]) <= max_distance:
                drop.add(j)
    return drop


# ---------------------------------------------------------------------------
# Holdout split
# ---------------------------------------------------------------------------
def split_holdout(names: list[str], num_holdout: int = 3, seed: int = 42):
    """Deterministically pick `num_holdout` names for evaluation only.

    Holdout photos are never used for training; Phase 5 compares generated images
    against them to measure fidelity on views the model has not memorised.
    """
    if len(names) <= num_holdout or not names:
        raise ValueError(f"Need more than {num_holdout} photos, got {len(names)}")
    rng = random.Random(seed)
    holdout = sorted(rng.sample(sorted(names), num_holdout))
    train = [n for n in sorted(names) if n not in holdout]
    return train, holdout


# ---------------------------------------------------------------------------
# Whole step
# ---------------------------------------------------------------------------
@dataclass
class PreprocessReport:
    raw_count: int
    blurry: dict[str, float]  # file -> sharpness score
    blur_cutoff: float
    duplicates: list[str]
    train: list[str]
    holdout: list[str]
    sharpness: dict[str, float]  # all scores, so the threshold can be tuned


def preprocess_product(
    raw_dir: Path,
    train_dir: Path,
    holdout_dir: Path,
    size: int = 1024,
    blur_threshold: float = 10.0,
    blur_relative: float = 0.5,
    blur_check_size: int = 512,
    dedupe_max_distance: int = 10,
    num_holdout: int = 3,
    seed: int = 42,
    crop_mode: str = "center",
) -> PreprocessReport:
    """raw/ -> (drop blurry, drop duplicates, crop 1024) -> train/ + holdout/ as PNG."""
    paths = list_images(raw_dir)
    all_images, sharpness = {}, {}
    for p in paths:
        all_images[p.name] = to_square(load_image(p), size, crop_mode)
        sharpness[p.name] = round(laplacian_variance(all_images[p.name], blur_check_size), 1)

    # Blur is judged relative to the other photos of the same product: how sharp a
    # photo "should" be depends on the scene (a smooth vase on white scores ~35, a
    # busy desk scene 300+), but camera shake makes one shot far softer than its set.
    cutoff = blur_cutoff(list(sharpness.values()), blur_threshold, blur_relative)
    blurry = {n: s for n, s in sharpness.items() if s < cutoff}
    images = {n: im for n, im in all_images.items() if n not in blurry}

    # Among duplicates keep the sharpest: sort by sharpness, best first.
    names = sorted(images, key=lambda n: -sharpness[n])
    hashes = [dhash(product_bbox_crop(images[n])) for n in names]
    dup_idx = find_duplicates(hashes, dedupe_max_distance)
    duplicates = sorted(names[i] for i in dup_idx)
    kept = [n for i, n in enumerate(names) if i not in dup_idx]

    train, holdout = split_holdout(kept, num_holdout, seed)
    for folder, subset in ((train_dir, train), (holdout_dir, holdout)):
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.png"):  # re-running must not leave stale files
            old.unlink()
        for n in subset:
            images[n].save(folder / f"{Path(n).stem}.png")

    return PreprocessReport(
        raw_count=len(paths),
        blurry=blurry,
        blur_cutoff=round(cutoff, 1),
        duplicates=duplicates,
        train=[f"{Path(n).stem}.png" for n in train],
        holdout=[f"{Path(n).stem}.png" for n in holdout],
        sharpness=sharpness,
    )
