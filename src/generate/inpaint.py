"""Approach B: real cut-out + SDXL inpainting of the background.

1. Place the real cut-out on a white 1024 canvas.
2. Mask = everything except the product (white = "paint here").
3. SDXL inpainting paints a new scene around the product (no LoRA needed: the
   product's identity comes from its real pixels).
4. Paste the exact product pixels back: inpainting passes the whole image through
   the VAE, which slightly changes even "kept" pixels; paste-back makes them exact.
Product is pixel-exact, but lighting and shadows may not match ("pasted-on" look).
"""

from __future__ import annotations

from PIL import Image, ImageOps

from src.config import GenerationSettings
from src.generate.compose import on_background, paste_back, place_product
from src.generate.engine import Engine, GenOutput, common_kwargs


def background_mask(product_mask: Image.Image) -> Image.Image:
    """Inpainting mask: 255 where the model may paint (background), 0 on the product."""
    return ImageOps.invert(product_mask.convert("L"))


def generate_inpaint(
    engine: Engine,
    cutout: Image.Image,
    prompt: str,
    seeds: list[int],
    negative: str,
    settings: GenerationSettings,
    height_frac: float = 0.6,
) -> GenOutput:
    engine.use_lora(None)
    placed, mask = place_product(cutout, settings.width, height_frac)
    init = on_background(placed)
    kwargs = common_kwargs(settings, prompt, negative)
    out = engine.run(
        engine.inpaint, seeds, image=init, mask_image=background_mask(mask), strength=0.99, **kwargs
    )
    out.images = [paste_back(img, init, mask, erode_px=1, blur_px=2) for img in out.images]
    return out
