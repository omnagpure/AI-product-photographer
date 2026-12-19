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

## Phase 1 — Photos and data prep

**What was built**

| Step | Code | What it does |
|---|---|---|
| Download | `src/data/abo.py` | picks evenly spaced views from an ABO spin, downloads only those, writes SOURCE.md attribution |
| Preprocess | `src/data/preprocess.py` | EXIF-rotate, pad or centre-crop to 1024², drop blurry (relative variance of Laplacian), drop near-duplicates (16×16 dHash on the product area), fixed-seed 3-photo holdout |
| Background removal | `src/data/remove_bg.py` | rembg U²-Net → RGBA cut-out + binary mask (+ mask coverage to spot failures) |
| Captions | `src/data/caption.py` | BLIP caption → `a photo of sks <class> <scene>`; never overwrites hand edits; validates the token |
| Class images | `src/data/class_images.py` | 100 × "a photo of a <class>" from plain SDXL, one seed each, resumable (GPU / Colab) |
| Orchestration | `src/data/prepare.py`, `make prepare PRODUCT=x` | runs all CPU steps, writes `reports/data/<product>.json` |
| Data card | `src/data/data_card.py`, `make data-card` | builds `data/DATA_CARD.md` from the JSON reports (no hand-typed numbers) |
| Product list | `data/products.yaml` | name → class noun, description, difficulty |

45 new CPU tests (60 total), using synthetic images and fake segmenter/captioner/downloader.

**Why these choices**

- **1024×1024 centre crop**: SDXL was trained at 1024²; training at its native size gives the
  best quality. Phone photos usually have the product centred, so a centre crop keeps it.
- **Variance of Laplacian**: the Laplacian is a second-derivative (edge) filter. Sharp photos have
  strong, varied edges → high variance; blur removes edges → low variance. Measured at a fixed
  512² so one threshold (default 100) works for every phone. All scores are saved, so the
  threshold is tuned on real data rather than guessed.
- **dHash for duplicates**: shrink to 9×8 grey and compare neighbouring pixels → 64 bits. Robust
  to small exposure/compression changes; Hamming distance ≤ 5 = near-duplicate. Duplicates add
  no new views and push the model to memorise one pose; the sharpest copy is kept.
- **Holdout chosen with a fixed seed** before training, never seen by training → Phase 5
  fidelity is measured on views the LoRA did not memorise.
- **Binary masks**: U²-Net gives soft alpha at edges; masks for inpainting/paste-back must be
  0/255, so alpha is thresholded at 128. Coverage near 0 or near 1 flags a failed cut-out.
- **Caption format `a photo of sks bottle on a wooden desk`**: "sks" is a rare token, so the LoRA
  can give it a new meaning (this product) without overwriting a common word. The class noun
  ties it to what the model already knows about bottles. Scene words in the caption soak up the
  background, so the table does not get baked into "sks bottle".
- **BLIP over Florence-2**: both permissively licensed; BLIP is native in `transformers` (no
  remote code to trust/break). Beam search (3 beams) makes captions deterministic.
- **Prior preservation class images**: training on ~15 photos of one bottle can make every
  "bottle" look like ours (language drift). A second loss on generic bottle images keeps the class
  general. 100 images (roadmap: 100–200) because each costs ~28 s on a T4 (measured in Phase 0):
  100 ≈ 47 min per class. One seed per image + skip-existing = survives Colab disconnects.
- **Prep runs on the laptop (CPU)**: rembg and BLIP-base are fast enough on CPU for ~20 photos;
  only class-image generation needs the GPU.
- **rembg pinned to 2.0.93**: 2.0.94 requires numpy ≥ 2.5.5, which conflicts with Colab's numba.

**Real-model check on the laptop (CPU, one synthetic drawn test image, 2026-12-19)**

- rembg U²-Net: model load 15.1 s, 0.7 s per 1024² image; mask coverage 0.094 vs ≈0.093
  expected from the drawn shape → accurate cut-out, edges clean.
- BLIP base: load 141.9 s (first download), 3.5 s per image. Caption was **wrong**:
  "a red fire exor on a white background" (garbled object, wrong scene). The rewrite still gave a
  valid `a photo of sks bottle ...` caption, but the scene words were wrong → this is why every
  caption is checked and fixed by hand before training.

**Data source change: ABO instead of own photos (decided 2026-12-19)**

Own photos were not available, so (after proposing options) all products come from the Amazon
Berkeley Objects 360° spins (CC BY 4.0): 72 turntable shots per product, 5° apart. 20 evenly
spaced views per product stand in for "15–20 phone photos". The Google DreamBooth dataset was
rejected for training (only 4–6 photos per object) and stays the planned benchmark.
Products cover the four difficulty types:

| Product | ABO spin | Tests |
|---|---|---|
| vase (teal drip-glaze ceramic) | daebaae5 | simple shape, plain colour |
| clock (wall clock, "De PARIS 1965" + numerals) | 85019426 | text/numbers; only views within ±60° |
| terrarium (glass + gold frame) | 56d3fd69 | transparent / reflective |
| pillow (yellow striped) | edf04f8e | soft fabric texture |

**Problems found on real data, and fixes (with the measurements that drove them)**

1. *Blur threshold 100 dropped every photo.* Vase views scored 31–45: smooth ceramic on a plain
   background has few edges even when perfectly sharp. A fixed threshold does not transfer
   between scenes, so blur is now relative: blurry = below max(10, 0.5 × the product's median).
   This still catches camera shake (one shot much softer than its set).
2. *dHash 8×8 dropped 18/20 vase views as duplicates.* Rotating a round vase 18° keeps the
   silhouette, so 8×8 hashes of the padded frame differed by only 0–6 bits. Measured options:

   | Hash | Distance between neighbouring views (min/median) |
   |---|---|
   | 8×8, whole frame | 0 / 2 of 64 bits |
   | 8×8, product area | 7 / 11 of 64 |
   | 16×16, whole frame | 23 / 29 of 256 |
   | **16×16, product area** | **43 / 54 of 256** |

   A true duplicate (same view, +4 brightness) is 1 bit apart with 16×16 on the product area →
   chosen, threshold 10 bits.
3. *Centre crop would cut tall products* (vase is 473×758) → `crop_mode: pad` pads to a square
   with the background colour (median of the border pixels).
4. *Bad scene words in captions.* BLIP described the products well ("a blue and white vase with
   drips of paint on it", "a black clock with gold numbers on it", "a brass and glass pyramid
   candle holder") but the rule took "on it" as the scene. Fixed: a preposition followed by a
   pronoun is skipped. Hand fix: all ABO shots share one setting, so `caption_scene: on a white
   background` is set per product → `a photo of sks vase on a white background`.
5. *Slow runs:* the network kept resetting connections to the Hugging Face Hub (5 retries per
   model load). Running with `HF_HUB_OFFLINE=1` once models are cached avoids it.

**Measured numbers** (source: `reports/data/<product>.json`, 2026-12-19)

| Product | Raw | Blurry dropped | Duplicates dropped | Train | Holdout | Cut-outs flagged |
|---|---|---|---|---|---|---|
| vase | 20 | 0 | 0 | 17 | 3 | 0 |
| clock | 20 | 0 | 2 | 15 | 3 | 0 |
| terrarium | 20 | 0 | 0 | 17 | 3 | 0 |
| pillow | 20 | 0 | 0 | 17 | 3 | 0 |

Source resolution is 473–1000 px per side, so every image is upscaled to 1024 (a known
limitation: slightly soft training images).

**Visual check of cut-outs**: vase, clock and pillow are clean (clock text stays legible at
oblique angles). **Terrarium glass is patchy**: the gold frame is kept but some glass panes are
removed and others keep a white haze; U²-Net is not built for transparent objects. Expected
consequence: approach B (pasting the exact cut-out) should look worst on the terrarium; a
failure case to measure in Phase 5.

**Status**: done-when met for product data (every product has 12+ captioned training images,
cut-outs, 3 holdout photos; `data/DATA_CARD.md` generated). Class images: run
`notebooks/01_prepare_data.ipynb` on Colab (4 classes × 100 images ≈ 4 × 47 min).
