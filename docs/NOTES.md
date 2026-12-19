# Project notes (one entry per phase)

## Phase 0 — Setup

**What was built**

- Repo layout from the roadmap (`src/`, `data/`, `notebooks/`, `tests/`, `reports/`, `docs/`).
- `src/config.py`: one place for paths, model IDs, default generation/training settings,
  `get_hf_token()` (reads `HF_TOKEN` from `.env` or Colab secrets) and `seed_everything()`.
- `src/generate/pipeline.py`: loads SDXL in fp16 with the fp16-fix VAE and wraps generation so
  every call returns the images **plus measured** seconds-per-image and peak GPU memory.
- `src/generate/smoke_test.py` + `notebooks/00_setup_colab.ipynb`: the Phase 0 check — load SDXL
  on a Colab T4, generate one seeded image, save image + `smoke_report.json` to Google Drive.
- Tooling: pinned `requirements.txt` (GPU stack) and `requirements-dev.txt` (CPU-only CI set),
  `pyproject.toml` (ruff, black, pytest), pre-commit, GitHub Actions CI, Makefile.
- 15 CPU-only tests (config, seeding, secret check, generation wrapper with a fake pipeline).

**Why these choices**

- **fp16 weights**: SDXL's UNet is ~2.6 B parameters. In fp32 the weights alone need ~10 GB for the
  UNet; fp16 halves that so SDXL fits on a 16 GB T4 with room for activations.
- **fp16-fix VAE**: the original SDXL VAE produces values too large for fp16 → NaN → black images.
  `madebyollin/sdxl-vae-fp16-fix` was fine-tuned to keep activations small with the same outputs.
- **Lazy imports of torch/diffusers**: CI runners have no GPU; importing heavy libraries only inside
  GPU functions lets 13 tests run in seconds with a fake pipeline (dependency injection).
- **torch not in requirements.txt**: Colab already has a CUDA-matched torch; reinstalling it can
  break CUDA. The Docker image (Phase 7) will pin its own torch.
- **Packages added per phase**: keeps Colab installs short and makes it clear which phase needs what.
- **Seeds**: `torch.Generator(...).manual_seed(42)` makes the diffusion noise identical across runs,
  so the same prompt + settings + seed reproduce the same image (on the same GPU/software).
- **Large files**: `.gitignore` + pre-commit `check-added-large-files` keep weights and images out
  of git; outputs go to `APP_OUTPUT_DIR` (Google Drive on Colab).

**Issues hit on the first Colab run (and fixes)**

- Colab now runs **Python 3.13**; CI uses 3.12.
- numpy pinned to **2.4.6** (not 2.5.x): Colab's preinstalled `numba` requires numpy < 2.5.
- pip warns that Colab's preinstalled `datasets` wants `huggingface-hub<2.0`. We need >= 2.4
  (required by transformers 5.27) and do not use `datasets`, so this warning is expected and harmless.
- "Disabling torchao" message: torchao is only for optional quantization, which we do not use.
- diffusers 0.43 removed `pipe.enable_vae_slicing()` → now `pipe.vae.enable_slicing()`
  (wrapped in `enable_vae_slicing()` so either API works), and renamed `torch_dtype` → `dtype`.
  Lesson: pinning exact versions makes such breaks show up once, at setup, not randomly later.

**Measured numbers** (source: `reports/phase0_smoke.json`, Colab Tesla T4, 2026-12-19)

| Metric | Value | Meaning |
|---|---|---|
| Pipeline load time | 41.8 s | Weights already downloaded; disk → GPU, fp16 |
| Seconds per image (first run) | 28.31 s | 1024×1024, 30 steps, guidance 6.0, seed 42; includes CUDA warm-up |
| Peak GPU memory | 8.95 GB | Of ~15 GB on a T4 → ~6 GB headroom for LoRA training extras |

Software: torch 2.14.1+cu130, diffusers 0.43.0, Python 3.13.18.
The 28 s/image is inside the roadmap's expected 20–40 s range for a T4. One image, one run:
a single measurement, not an average. Image saved on Drive (not in git).

**Status**: Phase 0 done — CI green on GitHub and SDXL generates an image on Colab.
