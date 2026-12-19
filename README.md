# AI Product Photographer

Turn a handful of ordinary product photos into studio-quality marketing images in any scene, by
fine-tuning **Stable Diffusion XL** with **DreamBooth + LoRA**, and compare three ways to keep the
product faithful: full generation, cut-out + inpainting, and a hybrid with ControlNet and
real-pixel paste-back.

[![CI](https://github.com/omnagpure/AI-product-photographer/actions/workflows/ci.yml/badge.svg)](https://github.com/omnagpure/AI-product-photographer/actions/workflows/ci.yml)
<!-- After deployment add: [![Demo](https://img.shields.io/badge/🤗-Demo-yellow)](https://huggingface.co/spaces/<user>/ai-product-photographer) and LoRA links -->

> **Status:** all code is written and tested on CPU (130 tests). GPU runs (training, generation,
> evaluation) are done on Colab; see [`docs/RUNBOOK.md`](docs/RUNBOOK.md) and [`docs/YOUR_TODO.md`](docs/YOUR_TODO.md). Results below appear
> only after those runs, copied from [`reports/results.md`](reports/results.md).

## The problem

Small sellers on Amazon, Flipkart and Meesho cannot afford professional product shoots. A model
fine-tuned on a product can produce catalogue and social-media images in minutes. But a pretty
image that changes the product (logo, text, shape) is useless to a seller, so the core question is
**which approach keeps the product most faithful**.

## How it works

```
product photos ─► pad/crop 1024² ─► blur + duplicate filter ─► holdout split
                     │
                     ├─► background removal (U²-Net) ─► cut-out + mask
                     └─► captions "a photo of sks vase on a white background"
                                   │
                     DreamBooth LoRA on SDXL (fp16, 8-bit Adam, prior preservation)
                                   │
       ┌───────────────────────────┼─────────────────────────────┐
   A: LoRA only            B: cut-out + inpainting      C: hybrid: LoRA + ControlNet-canny
   (natural, may drift)    (exact, may look pasted)        + real-pixel paste-back + colour match
       └───────────────────────────┴─────────────────────────────┘
                                   │
          contact shadow · invisible DCT watermark · "AI-generated" metadata
```

**Data:** 4 products from the Amazon Berkeley Objects 360° spins (CC BY 4.0), 20 views each,
chosen to test different difficulties: a ceramic vase (simple shape), a wall clock with text and
numerals, a glass terrarium (transparent/reflective) and a striped pillow (fabric texture). See
[`data/DATA_CARD.md`](data/DATA_CARD.md).
For comparison with published work, 3 subjects from Google's **DreamBooth benchmark** (can, alarm
clock, clay teapot) are scored with the paper's prompts and protocol in a separate table.

## Results

_Filled from [`reports/results.md`](reports/results.md) after the Colab runs: DINO, CLIP-I,
CLIP-T, diversity, text legibility (OCR) and seconds per image for the baseline and approaches A/B/C, the A/B/C
grids and the failure analysis._

## How to run

**Colab (GPU):** notebooks `01_prepare_data` → `02_train_lora_colab` →
`03_generate_and_evaluate_colab`; step-by-step in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

**Commands** (Linux/macOS/Colab; on Windows run the `python -m …` lines from the Makefile):

```bash
make prepare PRODUCT=vase      # download ABO views, crop, filter, cut-outs, captions (CPU)
make class-images PRODUCT=vase # prior-preservation images (GPU)
make train PRODUCT=vase        # DreamBooth LoRA (GPU)
make generate PRODUCT=all      # baseline + A/B/C (GPU)
make evaluate                  # metrics, grids, reports/results.md
make api                       # FastAPI on :8000 (GPU)
make demo                      # Gradio (gallery on CPU, live on GPU)
make deploy HF_USER=<you>      # gallery Space on Hugging Face
make test                      # 130 CPU tests
```

**Docker (GPU machine):**

```bash
docker build -t ai-product-photographer .
docker run --gpus all -p 8000:8000 -e HF_USER=<you> ai-product-photographer
```

**API:**

```bash
curl localhost:8000/health
curl -X POST localhost:8000/generate -H "Content-Type: application/json" \
  -d '{"product_id": "vase", "prompt": "on a marble table, morning sunlight", "approach": "C"}'
curl -X POST localhost:8000/generate -H "Content-Type: application/json" \
  -d '{"product_id": "clock", "preset": "diwali", "approach": "A", "num_images": 2, "seed": 42}'
curl -X POST localhost:8000/remove-background -F "file=@photo.jpg;type=image/jpeg" -o cutout.png
```

## Responsible use

- Use only products you own or have permission to show; no other companies' logos presented as yours.
- No people: prompts mentioning people, bodies, violence or adult content are blocked.
- Every output carries an invisible watermark and "AI-generated" PNG metadata.
- Generated images may not match the real product exactly: check before listing.

## Limitations and future work

Text on products and transparent objects are hard (background removal leaves glass patchy);
a GPU is needed for generation; source photos are low-resolution studio shots. Future work:
ControlNet-depth, Real-ESRGAN upscaling, SDXL Turbo for speed, own phone photos, multi-product
scenes, video.

## Tech stack

PyTorch · Hugging Face diffusers / transformers / peft / accelerate · SDXL · DreamBooth · LoRA ·
ControlNet · rembg (U²-Net) · BLIP · CLIP · DINOv2 · RapidOCR · MLflow · FastAPI ·
Gradio · Docker · pytest · ruff · black · pre-commit · GitHub Actions · Hugging Face Hub/Spaces

Docs: **[your to-do list](docs/YOUR_TODO.md)** · [notes per phase](docs/NOTES.md) · [licences](docs/LICENSES.md) · [runbook](docs/RUNBOOK.md)
