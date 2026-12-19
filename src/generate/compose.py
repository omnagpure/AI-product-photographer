"""Image operations shared by approaches B and C (CPU, numpy + PIL, fully testable).

- place_product:  put the real RGBA cut-out on a 1024 canvas where we want it.
- canny_edges:    edge map of the placed product = ControlNet layout condition (approach C).
- feather_mask:   soft-edged mask so pasted pixels blend instead of a hard cut line.
- paste_back:     put the *real* product pixels over a generated image (keeps logos/text exact).
- color_match:    nudge the pasted product's colour statistics toward the generated product,
                  so it picks up the scene's lighting tint.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def place_product(
    cutout: Image.Image,
    canvas_size: int = 1024,
    height_frac: float = 0.6,
    center_x: float = 0.5,
    bottom_frac: float = 0.88,
) -> tuple[Image.Image, Image.Image]:
    """Scale the cut-out to `height_frac` of the canvas, centre it horizontally at
    `center_x` and stand it on a "floor" at `bottom_frac` of the height.

    Returns (RGBA canvas with only the product, binary "L" mask 255 = product).
    """
    cut = cutout.convert("RGBA")
    bbox = cut.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
    if bbox is None:
        raise ValueError("cut-out has no product pixels (alpha is empty)")
    cut = cut.crop(bbox)
    scale = min(height_frac * canvas_size / cut.height, 0.9 * canvas_size / cut.width)
    cut = cut.resize((max(1, round(cut.width * scale)), max(1, round(cut.height * scale))))
    x = round(center_x * canvas_size - cut.width / 2)
    y = round(bottom_frac * canvas_size - cut.height)
    x = min(max(x, 0), canvas_size - cut.width)
    y = min(max(y, 0), canvas_size - cut.height)
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    canvas.paste(cut, (x, y), cut)
    mask = canvas.getchannel("A").point(lambda a: 255 if a >= 128 else 0)
    return canvas, mask


def on_background(placed: Image.Image, color=(255, 255, 255)) -> Image.Image:
    """Flatten the placed RGBA product onto a solid colour (input for inpainting)."""
    bg = Image.new("RGBA", placed.size, (*color, 255))
    bg.alpha_composite(placed)
    return bg.convert("RGB")


def canny_edges(img: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    """Canny edge map as a 3-channel image (the format ControlNet-canny expects).

    Canny = gradient magnitude + non-maximum suppression + hysteresis thresholds:
    thin, connected edges of the product's outline and inner details (text, seams).
    """
    import cv2

    gray = np.asarray(img.convert("L"))
    edges = cv2.Canny(gray, low, high)
    return Image.fromarray(np.stack([edges] * 3, axis=-1))


def feather_mask(mask: Image.Image, erode_px: int = 3, blur_px: int = 4) -> Image.Image:
    """Shrink the mask a little (hide cut-out fringe), then blur its edge.

    Inside the eroded area the result stays 255 (exact real pixels); only a thin
    band at the border becomes a 0-255 gradient that blends into the generation.
    """
    m = mask.convert("L")
    if erode_px > 0:
        m = m.filter(ImageFilter.MinFilter(2 * erode_px + 1))
    core = np.asarray(m) == 255
    if blur_px > 0:
        m = m.filter(ImageFilter.GaussianBlur(blur_px))
    arr = np.asarray(m).copy()
    # Re-erode the core by the blur radius and force it to exactly 255.
    inner = Image.fromarray((core * 255).astype(np.uint8)).filter(
        ImageFilter.MinFilter(2 * blur_px + 1)
    )
    arr[np.asarray(inner) == 255] = 255
    return Image.fromarray(arr, "L")


def color_match(
    product: Image.Image, reference: Image.Image, mask: Image.Image, strength: float = 0.3
) -> Image.Image:
    """Move the product's per-channel mean/std `strength` of the way toward the
    reference (generated) image's statistics inside the mask (Reinhard-style
    transfer, softened). strength=0 -> unchanged, 1 -> full transfer."""
    p = np.asarray(product.convert("RGB")).astype(np.float64)
    r = np.asarray(reference.convert("RGB")).astype(np.float64)
    m = np.asarray(mask.convert("L")) > 127
    if strength <= 0 or m.sum() < 10:
        return product.convert("RGB")
    out = p.copy()
    for c in range(3):
        pm, ps = p[..., c][m].mean(), p[..., c][m].std() + 1e-6
        rm, rs = r[..., c][m].mean(), r[..., c][m].std() + 1e-6
        matched = (p[..., c] - pm) / ps * rs + rm
        out[..., c] = (1 - strength) * p[..., c] + strength * matched
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def paste_back(
    generated: Image.Image,
    product_rgb: Image.Image,
    mask: Image.Image,
    erode_px: int = 3,
    blur_px: int = 4,
) -> Image.Image:
    """Alpha-blend real product pixels over the generated image with a feathered mask.

    result = alpha * product + (1 - alpha) * generated, alpha from feather_mask.
    Where alpha = 255 the output equals the real product exactly; shadows and
    reflections outside the mask come from the generation.
    """
    alpha = np.asarray(feather_mask(mask, erode_px, blur_px)).astype(np.float64)[..., None] / 255
    g = np.asarray(generated.convert("RGB").resize(mask.size)).astype(np.float64)
    p = np.asarray(product_rgb.convert("RGB")).astype(np.float64)
    out = alpha * p + (1 - alpha) * g
    return Image.fromarray(np.round(out).astype(np.uint8))
