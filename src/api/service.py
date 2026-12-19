"""Generation service behind the API and the demo: picks the approach, builds the
prompt, runs the engine. The API holds one instance (model loaded once at start-up)."""

from __future__ import annotations

import base64
import io
import time

from src.config import GenerationSettings, TrainingSettings, load_products


def to_base64_png(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class GenerationService:
    def __init__(self, engine=None, hf_user: str | None = None):
        self.engine = engine  # None until load(); tests inject a fake
        self.hf_user = hf_user
        self.products = load_products()

    def load(self):
        from src.generate.engine import Engine

        self.engine = self.engine or Engine()
        _ = self.engine.base  # load SDXL now, not on the first request
        return self

    def gpu_available(self) -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

    def loaded_loras(self) -> list[str]:
        active = getattr(self.engine, "active_lora", None)
        return [active] if active else []

    def lora_available(self, product: str) -> bool:
        from src.generate.run import lora_source

        try:
            lora_source(product, self.hf_user)
            return True
        except FileNotFoundError:
            return False

    def build_prompt(self, product: str, approach: str, scene: str) -> str:
        from src.generate.run import subject_for

        subject = subject_for(approach, self.products[product], TrainingSettings().identifier_token)
        return f"product photo of {subject} {scene}".strip()

    def generate(self, product: str, approach: str, prompt: str, seeds: list[int]):
        from src.generate.dreambooth import generate_dreambooth
        from src.generate.hybrid import generate_hybrid
        from src.generate.inpaint import generate_inpaint
        from src.generate.postprocess import finalize
        from src.generate.run import load_prompts, lora_source, pick_cutout

        neg = load_prompts()["negative"]
        s = GenerationSettings()
        start = time.perf_counter()
        if approach == "A":
            out = generate_dreambooth(
                self.engine, product, lora_source(product, self.hf_user), prompt, seeds, neg, s
            )
        elif approach == "B":
            out = generate_inpaint(self.engine, pick_cutout(product), prompt, seeds, neg, s)
        else:
            out = generate_hybrid(
                self.engine,
                product,
                lora_source(product, self.hf_user),
                pick_cutout(product),
                prompt,
                seeds,
                neg,
                s,
            )
        images = [finalize(i) for i in out.images]
        return (
            images,
            round(time.perf_counter() - start, 2),
            {"steps": s.num_inference_steps, "guidance": s.guidance_scale, **out.extra},
        )
