"""Step 2 of data prep: background removal -> RGBA cut-out + binary mask.

Cut-outs and masks are needed by approach B (inpaint around the real product)
and approach C (ControlNet from the cut-out, then paste real pixels back).
rembg runs U^2-Net, a salient-object segmentation network, via onnxruntime.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

# A segmenter takes an RGB image and returns an RGBA image whose alpha = foreground.
Segmenter = Callable[[Image.Image], Image.Image]


def make_rembg_segmenter(model_name: str = "u2net") -> Segmenter:
    """Build a rembg segmenter. The model session is created once and reused,
    otherwise every image would reload the ~170 MB network."""
    from rembg import new_session, remove

    session = new_session(model_name)

    def segment(img: Image.Image) -> Image.Image:
        return remove(img, session=session)

    return segment


def mask_from_alpha(rgba: Image.Image, threshold: int = 128) -> Image.Image:
    """Binary mask (mode "L", values 0 or 255) from the alpha channel.

    U^2-Net gives soft alpha at edges; generation masks must be strictly 0/255,
    so we threshold at the midpoint.
    """
    alpha = np.asarray(rgba.convert("RGBA"))[:, :, 3]
    return Image.fromarray(np.where(alpha >= threshold, 255, 0).astype(np.uint8), mode="L")


def mask_coverage(mask: Image.Image) -> float:
    """Fraction of the image that is product. ~0 or ~1 means segmentation failed."""
    return float((np.asarray(mask) > 0).mean())


def remove_background(img: Image.Image, segment: Segmenter) -> tuple[Image.Image, Image.Image]:
    """Return (cut-out RGBA, binary mask), both the same size as the input."""
    cutout = segment(img.convert("RGB")).convert("RGBA")
    if cutout.size != img.size:  # guard: some models resize internally
        cutout = cutout.resize(img.size, Image.LANCZOS)
    return cutout, mask_from_alpha(cutout)


def remove_bg_folder(
    src_dirs: list[Path], cutout_dir: Path, segment: Segmenter
) -> dict[str, float]:
    """Cut out every PNG in src_dirs; save <name>.png (RGBA) and <name>_mask.png.

    Returns mask coverage per file so suspicious masks can be checked by eye.
    """
    cutout_dir.mkdir(parents=True, exist_ok=True)
    for old in cutout_dir.glob("*.png"):  # re-runs start clean
        old.unlink()
    coverage = {}
    for d in src_dirs:
        for p in sorted(Path(d).glob("*.png")):
            cutout, mask = remove_background(Image.open(p), segment)
            cutout.save(cutout_dir / p.name)
            mask.save(cutout_dir / f"{p.stem}_mask.png")
            coverage[p.name] = round(mask_coverage(mask), 3)
    return coverage
