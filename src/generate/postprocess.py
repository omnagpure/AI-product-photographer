"""Phase 6 post-processing: soft contact shadow, invisible watermark, AI metadata.

Invisible watermark (DCT, frequency domain):
- Work on the brightness (Y) channel, split into 8x8 blocks (as JPEG does).
- Take each block's 2-D DCT: coefficients = how much of each spatial frequency
  the block contains. Coefficient (3, 2) is a mid frequency: changing it is not
  visible (unlike low frequencies) and survives compression (unlike the highest).
- Block k carries bit k mod 32 of the message: force the coefficient's sign
  (+ for 1, - for 0) with a minimum magnitude `strength`.
- Read back: sign of that coefficient in every block, majority vote per bit.
  Each bit is repeated in ~1000 blocks of a 1024x1024 image, so a few damaged
  blocks (e.g. from JPEG) do not flip the vote.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, PngImagePlugin
from scipy.fft import dctn, idctn

WATERMARK_TEXT = "AIPG"  # 4 ASCII chars = 32 bits: "AI Product Generated"
_COEF = (3, 2)
AI_METADATA = {
    "ai_generated": "true",
    "generator": "ai-product-photographer (Stable Diffusion XL + LoRA)",
    "notice": "AI-generated image. May not match the real product exactly.",
}


def _text_to_bits(text: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(text.encode("ascii"), dtype=np.uint8))


def _blocks(y: np.ndarray) -> tuple[np.ndarray, int, int]:
    h, w = (y.shape[0] // 8) * 8, (y.shape[1] // 8) * 8
    b = y[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)  # (by, bx, 8, 8)
    return b, h, w


def embed_watermark(img: Image.Image, text: str = WATERMARK_TEXT, strength: float = 12.0):
    """Return a copy of `img` with `text` hidden in the DCT of its brightness."""
    ycc = np.asarray(img.convert("YCbCr")).astype(np.float64)
    blocks, h, w = _blocks(ycc[..., 0])
    coeffs = dctn(blocks, axes=(2, 3), norm="ortho")
    bits = _text_to_bits(text)
    flat = coeffs.reshape(-1, 8, 8)
    target = np.where(bits[np.arange(len(flat)) % len(bits)] == 1, 1.0, -1.0)
    c = flat[:, _COEF[0], _COEF[1]]
    flat[:, _COEF[0], _COEF[1]] = target * np.maximum(np.abs(c), strength)
    y_new = idctn(flat.reshape(coeffs.shape), axes=(2, 3), norm="ortho")
    ycc[:h, :w, 0] = y_new.transpose(0, 2, 1, 3).reshape(h, w)
    out = np.clip(np.round(ycc), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "YCbCr").convert("RGB")


def read_watermark(img: Image.Image, n_bits: int = 32) -> np.ndarray:
    """Majority-vote the hidden bits back out of an image."""
    y = np.asarray(img.convert("YCbCr")).astype(np.float64)[..., 0]
    blocks, _, _ = _blocks(y)
    c = dctn(blocks, axes=(2, 3), norm="ortho").reshape(-1, 8, 8)[:, _COEF[0], _COEF[1]]
    idx = np.arange(len(c)) % n_bits
    votes = np.bincount(idx, weights=np.sign(c), minlength=n_bits)
    return (votes > 0).astype(np.uint8)


def detect_watermark(img: Image.Image, text: str = WATERMARK_TEXT, min_acc: float = 0.9):
    """(detected?, fraction of bits matching). Random images match ~50% of bits."""
    expected = _text_to_bits(text)
    acc = float((read_watermark(img, len(expected)) == expected).mean())
    return acc >= min_acc, acc


def add_contact_shadow(
    img: Image.Image, mask: Image.Image, opacity: float = 0.35, blur: int = 18
) -> Image.Image:
    """Darken a soft ellipse under the product's base so it sits on the surface
    instead of floating (helps approach B's "pasted-on" look)."""
    m = np.asarray(mask.convert("L")) > 127
    ys, xs = np.where(m)
    if len(xs) == 0:
        return img.convert("RGB")
    w, bottom = xs.max() - xs.min(), ys.max()
    cx = (xs.min() + xs.max()) / 2
    shadow = Image.new("L", img.size, 0)
    from PIL import ImageDraw

    ImageDraw.Draw(shadow).ellipse(
        [cx - 0.55 * w, bottom - 0.06 * w, cx + 0.55 * w, bottom + 0.06 * w], fill=255
    )
    s = np.asarray(shadow.filter(ImageFilter.GaussianBlur(blur))).astype(np.float64) / 255
    s[m] = 0  # never darken the product itself
    arr = np.asarray(img.convert("RGB")).astype(np.float64)
    arr *= (1 - opacity * s)[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def finalize(img: Image.Image, mask: Image.Image | None = None, shadow: bool = False):
    """Post-process one output: optional contact shadow, then the watermark."""
    if shadow and mask is not None:
        img = add_contact_shadow(img, mask)
    return embed_watermark(img)


def save_with_metadata(img: Image.Image, path, extra: dict | None = None) -> None:
    """Save PNG with "AI-generated" text chunks (visible to any metadata viewer)."""
    info = PngImagePlugin.PngInfo()
    for k, v in {**AI_METADATA, **(extra or {})}.items():
        info.add_text(k, str(v))
    img.save(path, pnginfo=info)
