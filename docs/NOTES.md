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

## Time-budget change (2026-12-19)

The Claude subscription ends tomorrow, so all remaining code (Phases 2–8) was written and
CPU-tested in one go, and the GPU steps are left as Colab notebooks to run afterwards
(`docs/RUNBOOK.md`). Cuts, each switchable back:

| Roadmap | Now | Why | Undo |
|---|---|---|---|
| 100–200 class images | 50 per class, 20 steps | ~16 min/class instead of ~47 | `num_class_images`, `class_image_steps` in `src/config.py` |
| Gradient accumulation 4 | 1 | each optimizer step = 1 forward/backward instead of 4 | `gradient_accumulation_steps` |
| ~100 steps per image (~1,700) | 500 steps | ≈ 30 passes over 17 images; T4 time | `--steps` |
| Full ablation (7+ runs) | 2 optional runs (rank 8, no prior) | each run = one more training | notebook 02 part B |
| 10 prompts × 4 images | 5 prompts × 2 seeds ("quick") | 160 instead of 640 images | `--full` |
| ControlNet depth + Canny | Canny only | depth adds a second ControlNet + depth model (memory/time on a T4) | future work |
| Real-ESRGAN upscaling | not done | optional in the roadmap | future work |
| `/train` endpoint | not done | optional in the roadmap | future work |

## Phase 2 — Baseline (code ready, GPU run pending)

`src/generate/dreambooth.py::generate_baseline`: plain SDXL with the product described in words
("a teal and white drip-glaze ceramic flower vase"), and approach B (cut-out + inpainting) as the
second baseline. Same prompts and seeds as every approach (`data/prompts/eval_prompts.yaml`).
This is the number fine-tuning must beat on DINO.

## Phase 3 — DreamBooth LoRA training (code ready, GPU run pending)

- `src/train/train_lora.py` wraps the official diffusers script, **downloaded at tag v0.43.0**
  to match the pinned diffusers (its arguments change between versions).
- Only PNGs are staged into the instance folder: the script opens every file there as an
  image, so caption `.txt` files would crash it (checked in the script source).
- All captions of a product are identical, so one `--instance_prompt` is used.
- Memory savers: fp16, gradient checkpointing (recompute activations in the backward pass
  instead of storing them), 8-bit Adam (optimizer state in 8 bits), batch 1, fp16-fix VAE.
- **LoRA**: instead of updating a weight matrix W (d×d), learn W + B·A with A (r×d), B (d×r),
  r = 16 → about 2·r·d instead of d² trainable numbers per layer, a few MB in total. That is
  why it fits on a T4 and the result is a small file that can be swapped per request.
- **Prior preservation**: class images in each batch with their own loss term (weight 1.0) keep
  "vase" general while "sks vase" becomes ours.
- Checkpoints every 100 steps to Drive, `--resume_from_checkpoint latest`, so Colab
  disconnects only lose minutes. Every run is logged to MLflow (params + training minutes).
- `push_lora_to_hub` uploads each LoRA with a model card (base model, trigger words, data
  source, licence).

## Phase 4 — Three approaches (code ready, GPU run pending)

`src/generate/engine.py` keeps **one** SDXL in GPU memory; the inpainting and ControlNet pipelines
are built with `from_pipe`, sharing the same UNet/VAE/text encoders (a second SDXL copy would not
fit in 16 GB). LoRAs are loaded/unloaded per product.

- **A** (`dreambooth.py`): LoRA + prompt "… sks vase …". Natural, but the product is redrawn.
- **B** (`inpaint.py`): real cut-out on a canvas, inverted mask, SDXL inpainting paints the
  background, then exact product pixels are pasted back (the VAE round-trip slightly alters even
  unmasked pixels).
- **C** (`hybrid.py`): Canny edges of the placed real product → ControlNet keeps shape and
  position while the LoRA makes it look like the product and lights it in the scene → colour
  match (30% Reinhard mean/std transfer toward the generated product) → paste real pixels back
  with a feathered mask (3 px erode, 4 px blur) → shadows/reflections stay generated.
- Checked on CPU with the real clock cut-out: Canny keeps "De PARIS" and "1965", the mask is
  clean, paste-back + contact shadow look right.

## Phase 5 — Evaluation (code ready, GPU run pending)

`src/evaluation/metrics.py` + `evaluate.py`: DINO (DINOv2-small CLS token) and CLIP-I against
the 3 holdout photos, CLIP-T against the prompt with "sks" removed, diversity between seeds,
seconds per image from the generation manifest. Writes `reports/metrics.csv`,
`summary.json`, `results.md` (tables generated from the JSON, never typed) and
`reports/grids/<product>.jpg`; logs to MLflow. `human_eval.py` builds 30 blind, randomised pairs
and computes win rates from the form answers.

Two problems found by running the real models on CPU (before any GPU run):
1. transformers 5 changed `CLIPModel.get_image_features` to return an output object instead of
   a tensor → crash. Fix: use its `pooler_output` (the 512-d projected embedding).
2. **LPIPS (roadmap) could not be used**: torchmetrics' LPIPS weights are an old pickle file
   that PyTorch ≥ 2.6 refuses to load safely (`weights_only=True`); Colab has PyTorch 2.14. The
   only workaround is disabling that safety check. Instead, **diversity = mean (1 − DINO cosine
   similarity) between the images of one prompt**: same idea (≈0 = copies = overfitting),
   measured in DINO feature space.

Sanity check with real models (CPU, real ABO photos vs the vase holdout set):

| Images | DINO | CLIP-I |
|---|---|---|
| 2 other vase views (same product) | 0.967 | 0.979 |
| 2 clock views (different product) | 0.028 | 0.567 |

CLIP-I still gives the clock 0.57 ("a decorative object on white" is semantically close);
DINO falls to ~0. This is why DINO is the main fidelity metric.

Why both DINO and CLIP-I: CLIP is trained to match images to text, so it rewards "any teal vase";
DINO is self-supervised to separate individual images, so it drops when the pattern or shape
changes. DINO is the main fidelity metric (as in the DreamBooth paper).

## Phase 6 — Post-processing (done, tested)

`src/generate/postprocess.py`:
- **Invisible watermark** written from scratch (no torch/onnx dependency): 32-bit message
  "AIPG" in the sign of DCT coefficient (3, 2) of every 8×8 brightness block, read back by
  majority vote. Measured on a real 1024² composite: 100% of bits recovered after JPEG
  quality 85; an unmarked image matches 56% (chance) → not detected. Mean pixel change < 3/255.
- PNG metadata: `ai_generated=true`, generator, notice, seed, prompt.
- Soft contact shadow under the product (for B's floating look); colour matching in C.

## Phase 7 — API, demo, Docker (code ready + tested; GPU latency pending)

- FastAPI (`src/api/main.py`): `/health`, `/products`, `/generate`, `/jobs/generate` +
  `/jobs/{id}` (background job, one GPU worker), `/remove-background`. Model loaded once at
  start-up (lifespan). Pydantic validation (≤ 4 images, prompt ≤ 300 chars, known approach),
  415/413/400 for bad uploads, 404 for unknown products.
- Prompt filter (`safety.py`): whole-word list for people, violence, adult content ("hands"
  blocked, "handle" allowed).
- Gradio (`app/gradio_app.py`): gallery mode (CPU, pre-generated results, A/B/C comparison,
  results table) and live mode (GPU).
- Dockerfile: CUDA 12.8 runtime, torch 2.16 cu128, weights downloaded at start-up (not baked in).
  Docker is not installed on the laptop, so the image is **not built or run yet**.

## Phase 8 — Deploy (code ready, run pending)

`src/deploy/space.py` builds a gallery (first seed of every approach/product/prompt, 512 px JPEG,
plus a real holdout photo and results.md) and uploads it with the Gradio app to a **free CPU
Hugging Face Space**. Live generation: Colab with a temporary public Gradio link.

Tests: 119 CPU tests (was 60) at that point — compose, watermark, metadata, shadow, prompt filter, API with a
fake service, metrics maths, report generation, human-eval scoring, training arguments, prompt
library, gallery build.

## Extras added on 2026-12-19 (CPU-tested; GPU runs pending)

### DreamBooth benchmark (roadmap: "use a public benchmark so results can be compared")

- `data/benchmark.yaml`: 3 subjects from Google's DreamBooth dataset: `db_can` (blue
  "TRANSATLANTIC IPA" beer can: text), `db_clock` (yellow alarm clock: numerals), `db_teapot`
  (brown clay teapot: texture). Kept in a separate file so the API, demo and "all products" loops
  never see them; commands given `--product db_can` find them (`load_products(include_benchmark=True)`).
- `src/data/dreambooth_bench.py` downloads the photos from the original GitHub repo (not
  re-hosted), writes SOURCE.md with the attribution.
- **Paper protocol**: all 4-6 photos are used for training *and* as the comparison set (no
  holdout, too few photos); the paper's 25 object prompts (`data/prompts/dreambooth_benchmark.yaml`,
  10 in the quick run); approach A only. Its scores go in a separate table, because the main
  products are scored against unseen holdout photos (harder, fairer).
- Honest caveat in the report: the paper used DINO ViT-S/16 and Imagen / SD 1.4; we use
  DINOv2-small and SDXL, so compare trends, not exact numbers.
- Prepared on CPU: can 6/6 photos, clock 6/6, teapot 4/5 (one dropped as blurry by the relative
  blur check, a shallow depth-of-field shot). BLIP's scene words were wrong ("next to a can of
  beer") or mentioned people ("in their hand"), so captions are plain: `a photo of sks can`.
- I first guessed the descriptions ("shiny metal teapot") and only corrected them after looking
  at the photos: always look at the data.

### Text legibility (roadmap optional metric)

`src/evaluation/text_legibility.py`: OCR (RapidOCR, Apache-2.0, onnxruntime, CPU) on each
generated image of a product with known printed text (`expected_text`: clock "De PARIS 1965",
can "TRANSATLANTIC IPA"); score = share of expected words read back (80% string similarity per
word, so one misread letter is OK but a garbled word is not). Real-photo reference (measured):
**1.000** on all 3 clock holdout photos and all 6 can photos, ~2 s/image on CPU. Diffusion
models often garble small text, so this is where A (redrawn) vs C (real pixels pasted back)
should differ most.

### GPU tests (roadmap testing plan)

`tests/test_gpu_reproducibility.py` (marked `gpu`, skipped in CI and without CUDA): same seed
gives the same image (mean pixel difference < 1, since CUDA kernels are not always bit-exact),
different seeds differ, watermark detected on a real generation. Run in notebook 03 cell 12.

### Other

- Pre-commit hook installed locally (ruff, black, large-file and private-key checks run on
  every commit).
- Tests: 130 CPU tests + 3 GPU tests.

### Colab fixes during the first training run

- Colab does not show output from child processes, so a failed training run only showed
  `CalledProcessError`. Notebooks now run commands through `src/utils/shell.run_live`, which
  streams the output and repeats the last 40 lines on failure.
- MLflow 3.18 refuses the folder store (`file:…/mlruns`) unless `MLFLOW_ALLOW_FILE_STORE=true`.
  Kept the folder store on purpose (a SQLite database on Google Drive's network filesystem can
  hit "database is locked"); one helper, `src.config.setup_mlflow`, sets it for training,
  evaluation and the notebook. Checked locally with the real MLflow 3.18.2.
