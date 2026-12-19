"""One SDXL model in GPU memory, shared by every approach.

`from_pipe` builds the inpainting and ControlNet pipelines from the already-loaded
text-to-image pipeline: they reuse the same UNet/VAE/text encoders instead of
loading a second ~7 GB copy, which would not fit on a 16 GB T4. LoRAs are loaded
into that shared UNet, so they affect whichever pipeline runs next.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from src.config import CONTROLNET_CANNY_ID, GenerationSettings


@dataclass
class GenOutput:
    images: list
    seeds: list[int]
    seconds_per_image: float
    extra: dict = field(default_factory=dict)


class Engine:
    def __init__(self, base_pipe=None, device: str = "cuda"):
        self.device = device
        self._base = base_pipe
        self._inpaint = None
        self._control = None
        self.active_lora: str | None = None

    # -- pipelines (built on first use) -----------------------------------------
    @property
    def base(self):
        if self._base is None:
            from src.generate.pipeline import load_sdxl_pipeline

            self._base = load_sdxl_pipeline(device=self.device)
        return self._base

    @property
    def inpaint(self):
        if self._inpaint is None:
            from diffusers import AutoPipelineForInpainting

            self._inpaint = AutoPipelineForInpainting.from_pipe(self.base)
        return self._inpaint

    @property
    def control(self):
        if self._control is None:
            import torch
            from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

            cn = ControlNetModel.from_pretrained(CONTROLNET_CANNY_ID, dtype=torch.float16)
            self._control = StableDiffusionXLControlNetPipeline.from_pipe(
                self.base, controlnet=cn.to(self.device)
            )
        return self._control

    # -- LoRA --------------------------------------------------------------------
    def use_lora(self, name: str | None, path: str | Path | None = None, scale: float = 0.9):
        """Activate product LoRA `name` (local folder or Hub repo id), or none if None."""
        if name is not None and name == self.active_lora:
            self.base.set_adapters([name], adapter_weights=[scale])
            return
        if self.active_lora is not None:
            self.base.unload_lora_weights()  # back to the plain base model
            self.active_lora = None
        if name is not None:
            self.base.load_lora_weights(str(path), adapter_name=name)
            self.base.set_adapters([name], adapter_weights=[scale])
            self.active_lora = name

    # -- run -----------------------------------------------------------------------
    def run(self, pipe, seeds: list[int], **kwargs) -> GenOutput:
        """One image per seed (each seed reproducible on its own), timed."""
        import torch

        images = []
        start = time.perf_counter()
        for s in seeds:
            g = torch.Generator(device=self.device).manual_seed(s)
            images.append(pipe(generator=g, num_images_per_prompt=1, **kwargs).images[0])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per = (time.perf_counter() - start) / max(len(seeds), 1)
        return GenOutput(images=images, seeds=list(seeds), seconds_per_image=round(per, 2))


def common_kwargs(settings: GenerationSettings, prompt: str, negative: str) -> dict:
    return {
        "prompt": prompt,
        "negative_prompt": negative,
        "num_inference_steps": settings.num_inference_steps,
        "guidance_scale": settings.guidance_scale,
        "width": settings.width,
        "height": settings.height,
    }
