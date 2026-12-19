# Licences

Every base model, dataset and library-supplied model is recorded here **before** it is used.
Licences were read from the Hugging Face model metadata on the date shown.

## Models

| Model | Used for | Licence | Gated? | Checked | Notes |
|---|---|---|---|---|---|
| `stabilityai/stable-diffusion-xl-base-1.0` | Base model (Phase 0+) | CreativeML Open RAIL++-M | No | 2026-12-19 | Commercial use allowed; use-based restrictions (no harmful/illegal use, no impersonation). Restrictions pass on to derived LoRAs and outputs. |
| `madebyollin/sdxl-vae-fp16-fix` | fp16-safe VAE for SDXL | MIT | No | 2026-12-19 | Same VAE behaviour, no NaNs in fp16. |
| `stable-diffusion-v1-5/stable-diffusion-v1-5` | Fallback only (if SDXL won't fit) | CreativeML OpenRAIL-M | No | 2026-12-19 | Not used unless Colab memory fails. |

## Datasets

| Dataset | Licence | Checked | Notes |
|---|---|---|---|
| Own product photos | Own work | — | Only products we own / may show in a portfolio. |
| Google DreamBooth benchmark | _to check in Phase 1_ | — | |

## Still to check (added in the phase that uses them)

BLIP / Florence-2 (Phase 1), rembg U²-Net / BiRefNet (Phase 1), ControlNet SDXL depth + Canny and
Depth Anything / MiDaS (Phase 4), SDXL inpainting (Phase 2/4), DINOv2 and OpenCLIP weights
(Phase 2/5), Real-ESRGAN (Phase 6).
