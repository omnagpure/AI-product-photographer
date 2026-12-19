"""Approach A: DreamBooth LoRA alone (and the Phase 2 no-fine-tuning baseline).

Both are plain text-to-image. The only difference:
- baseline: base SDXL, product described in words ("a teal and white ... vase")
- A:        base SDXL + the product's LoRA, product named by its identifier ("sks vase")
Most natural lighting and placement, but details (text, logos, shape) can drift,
because the product is regenerated from scratch every time.
"""

from __future__ import annotations

from src.config import GenerationSettings
from src.generate.engine import Engine, GenOutput, common_kwargs


def generate_baseline(
    engine: Engine, prompt: str, seeds: list[int], negative: str, settings: GenerationSettings
) -> GenOutput:
    engine.use_lora(None)
    return engine.run(engine.base, seeds, **common_kwargs(settings, prompt, negative))


def generate_dreambooth(
    engine: Engine,
    product: str,
    lora_path: str,
    prompt: str,
    seeds: list[int],
    negative: str,
    settings: GenerationSettings,
    lora_scale: float = 0.9,
) -> GenOutput:
    engine.use_lora(product, lora_path, lora_scale)
    out = engine.run(engine.base, seeds, **common_kwargs(settings, prompt, negative))
    out.extra["lora_scale"] = lora_scale
    return out
