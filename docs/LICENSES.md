# Licences

Every base model, dataset and library-supplied model is recorded here **before** it is used.
Licences were read from the Hugging Face model metadata on the date shown.

## Models

| Model | Used for | Licence | Gated? | Checked | Notes |
|---|---|---|---|---|---|
| `stabilityai/stable-diffusion-xl-base-1.0` | Base model (Phase 0+) | CreativeML Open RAIL++-M | No | 2026-12-19 | Commercial use allowed; use-based restrictions (no harmful/illegal use, no impersonation). Restrictions pass on to derived LoRAs and outputs. |
| `madebyollin/sdxl-vae-fp16-fix` | fp16-safe VAE for SDXL | MIT | No | 2026-12-19 | Same VAE behaviour, no NaNs in fp16. |
| `stable-diffusion-v1-5/stable-diffusion-v1-5` | Fallback only (if SDXL won't fit) | CreativeML OpenRAIL-M | No | 2026-12-19 | Not used unless Colab memory fails. |
| `Salesforce/blip-image-captioning-base` | Auto-captions (Phase 1) | BSD-3-Clause | No | 2026-12-19 | Chosen over Florence-2 (MIT) because BLIP is built into `transformers` (no `trust_remote_code`). |
| U²-Net (`u2net.onnx` via rembg) | Background removal (Phase 1) | Apache-2.0 (xuebinqin/U-2-Net) | No | 2026-12-19 | Downloaded by rembg on first use. |
| `diffusers/controlnet-canny-sdxl-1.0` | Approach C layout control | OpenRAIL++ | No | 2026-12-19 | Same licence family as SDXL. |
| `openai/clip-vit-base-patch32` | CLIP-I / CLIP-T metrics | MIT (github.com/openai/CLIP; HF card has no licence tag) | No | 2026-12-19 | |
| `facebook/dinov2-small` | DINO fidelity metric | Apache-2.0 | No | 2026-12-19 | |
| RapidOCR 3.10.1 (PaddleOCR models on onnxruntime) | Text legibility metric | Apache-2.0 (RapidAI/RapidOCR; PaddleOCR models Apache-2.0) | No | 2026-12-19 | Models downloaded on first use. |
| diffusers `train_dreambooth_lora_sdxl.py` (tag v0.43.0) | LoRA training script | Apache-2.0 | — | 2026-12-19 | Downloaded at run time, not vendored. |

## Libraries with model code

| Library | Licence | Checked |
|---|---|---|
| rembg 2.0.93 | MIT | 2026-12-19 |
| onnxruntime 1.32.0 | MIT | 2026-12-19 |
| pillow-heif 1.9.0 | BSD-3-Clause | 2026-12-19 |

## Datasets

| Dataset | Licence | Checked | Notes |
|---|---|---|---|
| Amazon Berkeley Objects (ABO) — 360° spin images | CC BY 4.0 | 2026-12-19 | **Source of all product photos.** Attribution required: Collins et al., "ABO: Dataset and Benchmarks for Real-World 3D Object Understanding", CVPR 2022. Per-product `SOURCE.md` lists the spin id and views. Products are Amazon house brands (Stone & Beam, Rivet) with no visible logos; product names are used only to identify the source. Images are not committed to git (downloaded by `src/data/abo.py`). |
| Google DreamBooth benchmark (github.com/google/dreambooth) | Repo: CC-BY-4.0; images: Unsplash Licence or taken by the authors (`dataset/references_and_licenses.txt`) | 2026-12-19 | Research benchmark use is allowed. Attribute the authors (Ruiz et al., 2023). Do not redistribute the photos as a dataset; download them from the original repo. Used subjects: `can`, `clock`, `teapot` (`data/benchmark.yaml`); photos are downloaded at run time and git-ignored, never committed. |

## Not used (would need checking first)

BiRefNet, ControlNet-depth + Depth Anything / MiDaS, Real-ESRGAN (see NOTES: cut for time).
SDXL inpainting uses the SDXL base weights themselves (`AutoPipelineForInpainting.from_pipe`),
so no extra model/licence.
