"""Phase 0 smoke test: load SDXL on the GPU and generate one image.

Run with `make smoke` or `python -m src.generate.smoke_test`.
Saves the image and a JSON file of measured numbers (load time, seconds per
image, peak GPU memory) to OUTPUT_DIR/phase0/, which on Colab is Google Drive.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

from src.config import OUTPUT_DIR, SDXL_BASE_ID, GenerationSettings, seed_everything
from src.generate.pipeline import generate, load_sdxl_pipeline

PROMPT = "product photo of a stainless steel water bottle on a marble table, soft studio lighting"


def main() -> dict:
    import diffusers
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU. On Colab: Runtime > Change runtime type > T4 GPU.")

    settings = GenerationSettings()
    seed_everything(settings.seed)

    t0 = time.perf_counter()
    pipe = load_sdxl_pipeline()
    load_seconds = round(time.perf_counter() - t0, 2)

    # The first call includes CUDA warm-up; we report it as-is (not a steady-state number).
    result = generate(pipe, PROMPT, settings, num_images=1)

    out_dir = OUTPUT_DIR / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = out_dir / "sdxl_smoke_seed42.png"
    result.images[0].save(image_path)

    report = {
        "phase": 0,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": SDXL_BASE_ID,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "python": platform.python_version(),
        "load_seconds": load_seconds,
        "seconds_per_image_first_run": result.seconds_per_image,
        "peak_gpu_memory_gb": result.peak_gpu_memory_gb,
        "settings": result.settings,
        "image": str(image_path),
    }
    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
