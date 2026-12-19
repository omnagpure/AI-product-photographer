"""Approach C (hybrid): LoRA + ControlNet layout + real-pixel paste-back.

1. Place the real cut-out where we want it; take its Canny edges.
2. Generate with the product LoRA + ControlNet-canny: the model draws the product
   with the right shape and position *and* lights it naturally, with matching
   shadows and reflections in the scene.
3. Colour-match the real product toward the generated one (picks up the scene's
   light tint), then paste the real pixels over it with a feathered mask.
Result: generated lighting/shadows around a product whose pixels (logos, text) are real.
"""

from __future__ import annotations

from PIL import Image

from src.config import GenerationSettings
from src.generate.compose import canny_edges, color_match, on_background, paste_back, place_product
from src.generate.engine import Engine, GenOutput, common_kwargs


def generate_hybrid(
    engine: Engine,
    product: str,
    lora_path: str,
    cutout: Image.Image,
    prompt: str,
    seeds: list[int],
    negative: str,
    settings: GenerationSettings,
    lora_scale: float = 0.9,
    control_scale: float = 0.6,
    color_strength: float = 0.3,
    height_frac: float = 0.6,
) -> GenOutput:
    engine.use_lora(product, lora_path, lora_scale)
    placed, mask = place_product(cutout, settings.width, height_frac)
    product_rgb = on_background(placed)
    control = canny_edges(product_rgb)
    out = engine.run(
        engine.control,
        seeds,
        image=control,
        controlnet_conditioning_scale=control_scale,
        **common_kwargs(settings, prompt, negative),
    )
    out.images = [
        paste_back(gen, color_match(product_rgb, gen, mask, color_strength), mask)
        for gen in out.images
    ]
    out.extra.update(lora_scale=lora_scale, control_scale=control_scale)
    return out
