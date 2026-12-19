# Runbook: finish the project on your own

Everything below runs on **Google Colab (T4 GPU)** from the notebooks in `notebooks/`. All big
files (product images, class images, LoRAs, generated images, MLflow runs) are saved to
`MyDrive/ai-product-photographer/` on Google Drive, so a disconnect never loses work: re-run
the same cell and it continues where it stopped.

Open a notebook in Colab: **File → Open notebook → GitHub → `omnagpure/AI-product-photographer`**.
Always: **Runtime → Change runtime type → T4 GPU**, then **Run all**.

## One-time setup

1. Hugging Face token with **Write** access: huggingface.co → Settings → Access Tokens.
   In Colab: 🔑 Secrets → add `HF_TOKEN` → turn on *Notebook access*.
2. (For step 4.11 only) GitHub token: github.com → Settings → Developer settings →
   Fine-grained tokens → only this repo → *Contents: Read and write*. Colab secret `GH_TOKEN`.

## Steps

| # | Notebook | What it does | Time on a free T4 |
|---|---|---|---|
| 1 | `01_prepare_data.ipynb` | Product data from ABO + 50 class images per class | ~1 h |
| 2 | `02_train_lora_colab.ipynb` | Trains 4 LoRAs (500 steps each), uploads them to the Hub | measure (expect 20–60 min each) |
| 3 | `03_generate_and_evaluate_colab.ipynb` cells 1–6 | Baseline + A/B/C images, metrics, grids, watermark check | ~1.5–2 h |
| 4 | `03_…` cell 7 | API latency measurement | ~5 min |
| 5 | `03_…` cell 9 | **Deploys the gallery Space** → `https://huggingface.co/spaces/<you>/ai-product-photographer` | ~3 min |
| 6 | `03_…` cell 11 | Pushes `reports/` (results.md, metrics.csv, grids) to GitHub | 1 min |

Free Colab gives a limited number of GPU hours per day. If it says "cannot connect to GPU",
wait until the next day and re-run: every step resumes.

## After the runs: fill in the README

1. Open `reports/results.md` on GitHub (written by the evaluation, never by hand).
2. Copy its tables into the README "Results" section and fill the resume bullet
   ("raised DINO from X to Y") **with those exact numbers**. Check every number in the README
   against `reports/results.md` (roadmap rule: real numbers only).
3. Look at `reports/grids/*.jpg` and write 3–5 failure examples in `reports/results.md`
   "Failure analysis" (garbled text, pasted-on look, floating product, wrong shadows…) and
   which approach avoids each.
4. Add the Space link and the Hub LoRA links as README badges.
5. Record a demo GIF of the Space (e.g. ScreenToGif on Windows) and add it to the README.

## Optional extras (if GPU time is left)

- **DreamBooth benchmark** (~2 h in total): notebook 01 part C (download + class images for
  can/teapot) → notebook 02 part C (3 LoRAs) → notebook 03 cell 3b (uncomment) → re-run cell 4.
  `reports/results.md` gets a "DreamBooth benchmark" table.
- **GPU tests**: notebook 03 cell 12 (same seed → same image).

- Ablation (notebook 02, part B): rank 8 vs 16, prior preservation on/off, 1000 steps,
  text-encoder training. Then generate with each run and compare DINO / CLIP-T.
- Full evaluation set: `python -m src.generate.run --product all --full` (10 prompts × 4 seeds).
- Human evaluation: notebook 03 cell 8 builds 30 blind pairs in
  `reports/human_eval/images/`. Put them in a Google Form (two questions per pair), export the
  answers to `reports/human_eval/responses.csv` (columns `pair_id,fidelity,listing`, values
  `left`/`right`), run `python -m src.evaluation.human_eval score`, then re-run the evaluation
  to add the win-rate table.
- Live demo for interviews: notebook 03 cell 10 (`LIVE=1 SHARE=1`) gives a temporary public
  Gradio link while Colab runs.
- Docker on a GPU machine: `docker build -t ai-product-photographer .` then
  `docker run --gpus all -p 8000:8000 -e HF_USER=<you> ai-product-photographer`.

## If something breaks

- `pip` dependency warnings about `datasets`/`numba` on Colab: expected, harmless.
- Out of memory (CUDA OOM) in training: in `src/config.py` set `resolution = 768`, or run with
  `--no-prior`.
- Out of memory in generation (approach C loads ControlNet as well): Runtime → Restart session
  and run again (it resumes); or generate one approach at a time:
  `python -m src.generate.run --approaches C`.
- An API change in a library: the versions are pinned in `requirements.txt`; do not upgrade.
- Tests locally: `pip install -r requirements-dev.txt` then `python -m pytest -q`.
