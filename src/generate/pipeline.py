"""Load the base SDXL pipeline and generate images with timing + memory stats.

Used by the Phase 0 Colab smoke test, and later by approaches A/B/C, the API and
the demo. Heavy libraries (torch, diffusers) are imported inside functions so
that the rest of the package, and the CI tests, run without a GPU.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

from src.config import (
    SDXL_BASE_ID,
    SDXL_VAE_FP16_ID,
    GenerationSettings,
    get_hf_token,
)


@dataclass
class GenerationResult:
    """Images plus the numbers we report (never invented: measured here)."""

    images: list[Any]
    settings: dict
    seconds_total: float
    seconds_per_image: float
    peak_gpu_memory_gb: float | None


def load_sdxl_pipeline(model_id: str = SDXL_BASE_ID, device: str = "cuda"):
    """Load SDXL base in fp16 with the fp16-safe VAE.

    fp16 halves memory (weights ~7 GB instead of ~14 GB), which is what makes
    SDXL fit on a 16 GB T4. The fp16-fix VAE avoids black/NaN images.
    """
    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    token = get_hf_token()
    # diffusers >= 0.43 names the precision argument `dtype` (was `torch_dtype`).
    vae = AutoencoderKL.from_pretrained(SDXL_VAE_FP16_ID, dtype=torch.float16, token=token)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        vae=vae,
        dtype=torch.float16,
        variant="fp16",  # download the fp16 weight files (half the size)
        use_safetensors=True,
        token=token,
    )
    pipe = pipe.to(device)
    enable_vae_slicing(pipe)
    return pipe


def enable_vae_slicing(pipe) -> None:
    """Decode latents one image at a time to lower peak memory at 1024px.

    diffusers 0.43 removed `pipe.enable_vae_slicing()`; slicing now lives on the
    VAE itself (`pipe.vae.enable_slicing()`). Support both so a version change
    does not break loading.
    """
    vae = getattr(pipe, "vae", None)
    if vae is not None and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    elif hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()


def _make_generator(seed: int, device: str):
    """A seeded torch.Generator: same seed + settings -> same image."""
    import torch

    return torch.Generator(device=device).manual_seed(seed)


def generate(
    pipe,
    prompt: str,
    settings: GenerationSettings | None = None,
    num_images: int = 1,
    device: str = "cuda",
    generator=None,
) -> GenerationResult:
    """Run text-to-image and measure wall-clock time and peak GPU memory.

    `pipe` and `generator` can be injected, so tests use a fake pipeline on CPU.
    """
    settings = settings or GenerationSettings()
    if generator is None:
        generator = _make_generator(settings.seed, device)

    cuda = _cuda_module(device)
    if cuda is not None:
        cuda.reset_peak_memory_stats()
        cuda.synchronize()

    start = time.perf_counter()
    output = pipe(
        prompt=prompt,
        negative_prompt=settings.negative_prompt,
        num_inference_steps=settings.num_inference_steps,
        guidance_scale=settings.guidance_scale,
        width=settings.width,
        height=settings.height,
        num_images_per_prompt=num_images,
        generator=generator,
    )
    if cuda is not None:
        cuda.synchronize()  # wait for the GPU so the timing is real
    elapsed = time.perf_counter() - start

    peak_gb = cuda.max_memory_allocated() / 1024**3 if cuda is not None else None
    return GenerationResult(
        images=list(output.images),
        settings={**asdict(settings), "prompt": prompt, "num_images": num_images},
        seconds_total=round(elapsed, 2),
        seconds_per_image=round(elapsed / num_images, 2),
        peak_gpu_memory_gb=round(peak_gb, 2) if peak_gb is not None else None,
    )


def _cuda_module(device: str):
    """Return torch.cuda if we are really on a GPU, else None."""
    if not device.startswith("cuda"):
        return None
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda if torch.cuda.is_available() else None
