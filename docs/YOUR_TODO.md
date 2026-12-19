# Your to-do list: finishing the project

All the code is written and tested. What is left needs either a **GPU** (Google Colab), **other
people** (a survey), or **you** (looking at results, writing about them, preparing to explain
them). This page lists every step in order, says why it matters, and how to do it.

Tick the boxes as you go (edit this file on GitHub, or keep a copy).

**Time needed:** about 1 day of Colab runs (spread over 2–3 days on free Colab) + about
1 day of your own work.

---

## Part 1: Run the GPU steps on Colab (needed)

Without these there are no results, so nothing else can be finished. The exact clicks are in
[`RUNBOOK.md`](RUNBOOK.md); here is what each step is for.

- [ ] **1.1 Class images: `notebooks/01_prepare_data.ipynb`** (~1 h)
  Makes 50 generic pictures of each class ("a photo of a vase", "a clock" …). During training
  they remind the model what an ordinary vase looks like, so it learns *your* vase without
  forgetting all the others (this is called **prior preservation**).
  ✅ Done when: 4 preview grids show varied, normal-looking objects.

- [ ] **1.2 Train the LoRAs: `notebooks/02_train_lora_colab.ipynb`** (~20–60 min per product)
  Teaches SDXL each product. A **LoRA** is a small add-on file (a few MB) instead of a new copy of
  the 7 GB model. Before you start, make sure your Colab secret `HF_TOKEN` has **Write** access,
  because this notebook uploads the LoRAs to your Hugging Face account.
  ✅ Done when: cell 5 prints a training time for every product, and your Hugging Face profile
  shows 4 models named `ai-product-photographer-<product>-lora`.

- [ ] **1.3 Generate, evaluate, deploy: `notebooks/03_generate_and_evaluate_colab.ipynb`** (~2 h)
  Makes the images with all 4 methods (plain SDXL, A, B, C), scores them, builds the comparison
  grids, deploys the website, and sends the results back to GitHub.
  Before you start: add a Colab secret `GH_TOKEN` (see RUNBOOK "One-time setup") so cell 11 can
  push the results.
  ✅ Done when: `reports/results.md` appears on GitHub, and
  `https://huggingface.co/spaces/<your-username>/ai-product-photographer` opens.

> **If Colab disconnects or says "no GPU available":** wait (free GPU time refills daily) and
> run the same notebook again. Every step continues where it stopped; nothing is lost.
>
> **If a cell shows a red error:** read the last line first. The common ones are in RUNBOOK
> "If something breaks". Library errors are often fixed by **Runtime → Restart session**
> and running again.

---

## Part 2: Look at your results (needed, about 1–2 hours)

Numbers alone don't make a good project. You need to *see* what worked and what didn't, and say
so honestly. Interviewers ask about this more than anything else.

- [ ] **2.1 Open the grids**: `reports/grids/<product>.jpg` on GitHub. Each grid has one
  row per method, and the first column is a real photo of the product.
  For each product, write down in a notebook or text file:
  - Which method looks most like the real product? Look at the logo, text, shape and colours.
  - Which method looks most natural? Look at the lighting, shadows, and whether the product
    looks like it's really in the scene.
  - Anything weird: extra objects, melted text, a floating product, wrong reflections?

- [ ] **2.2 Write the failure analysis**: open `reports/results.md`, add a section
  `## Failure analysis` at the end, and describe **3–5 failures**. For each one: which
  product, which method, what went wrong, a guess *why*, and which method avoids it. Example
  of the style (yours must describe what you actually see):
  > *Clock, approach A: the "De PARIS" text comes out garbled. A redraws the whole product
  > and diffusion models are weak at small text; approach C pastes back the real pixels, so the
  > text stays readable (see text-legibility table).*

  Things to check, because they are typical problems:
  - **clock**: text and numbers (use the *Text legibility* table).
  - **terrarium**: glass. Background removal struggles with transparent objects, so B and C
    may show holes or halos.
  - **pillow**: the stripe pattern. Does A keep the pattern?
  - **B in general**: does the product look "pasted on" (wrong light, no proper shadow)?

- [ ] **2.3 Check the numbers make sense**: in `reports/results.md`, the methods that paste
  real pixels (B, C) should normally have **higher DINO** (fidelity) than A and the baseline.
  If something looks odd (for example, the baseline beats everything), look at the grid
  images to find out why before writing anything.

---

## Part 3: Human evaluation (recommended, about 2 hours plus waiting for answers)

Metrics like DINO are only a stand-in for "does it look like the product?". Asking real people
is the strongest evidence, and it's a great interview talking point.

- [ ] **3.1 Build the pairs**: notebook 03, cell 8. It creates 30 image pairs in
  `reports/human_eval/images/` (pair_01.jpg …) and a key file, `reports/human_eval/pairs.csv`,
  that records which method made
  which side. People must **not** see that key: the test is "blind" so nobody favours a method.
- [ ] **3.2 Make a Google Form**: one section per pair, showing the pair image, with two
  questions, each with the options *Left* / *Right*:
  1. "Which image looks more like the real product?"
  2. "Which would you use in an online shop listing?"
  Add one real product photo at the top so people know what the product looks like.
- [ ] **3.3 Collect 15–20 answers**: send it to classmates, friends and family. That's enough
  for a student project. Say in the README how many people answered.
- [ ] **3.4 Score it**: export the answers from Google Forms as a CSV and reshape it into
  `reports/human_eval/responses.csv` with columns `pair_id,fidelity,listing`, one row per
  person per pair, with values `left` or `right`. Then run
  `python -m src.evaluation.human_eval score` and re-run the evaluation (notebook 03 cell 4). A
  "Human preference" table appears in `results.md`.

---

## Part 4: Finish the README (needed, about 1–2 hours)

The README is what recruiters see first. The rule from your roadmap: **every number must come
from `reports/`**. Never type a number from memory or round it up.

- [ ] **4.1 Results tables**: copy the tables from `reports/results.md` into the README
  "Results" section. Replace the line *"Filled from reports/results.md after the Colab runs"*.
- [ ] **4.2 Add the comparison image**: one grid image near the top of the README, e.g.
  `![Comparison](reports/grids/clock.jpg)`.
- [ ] **4.3 Add the links**:
  - the Space (live gallery)
  - your 4 LoRA models on Hugging Face
  - remove the comment line `<!-- After deployment add: ... -->` and put real badges there.
- [ ] **4.4 Demo GIF**: record your screen while you click through the Space, 10–20 seconds.
  On Windows use **ScreenToGif** (free); keep it under ~10 MB. Save it as
  `reports/demo.gif` and add `![Demo](reports/demo.gif)` at the top of the README.
- [ ] **4.5 Remove the "Status" note** at the top of the README once the results are in.
- [ ] **4.6 Update the status lines in `docs/NOTES.md`**: change "GPU run pending" to the real
  outcome, and add the measured training minutes per product (from notebook 02 cell 5).

---

## Part 5: Resume and interview prep (needed)

- [ ] **5.1 Resume bullets**: your roadmap has templates with X, Y, Z. Fill them in **only
  with numbers from `reports/results.md`**. A shape that works (fill in your real numbers):
  > Fine-tuned SDXL with DreamBooth + LoRA (fp16, 8-bit Adam, Colab T4) on 4 products;
  > compared 3 generation pipelines; the hybrid (LoRA + ControlNet + real-pixel paste-back)
  > raised DINO product fidelity from **X** (baseline) to **Y**, measured on unseen photos.
  > Deployed as a FastAPI service + Hugging Face Space, with 130 automated tests and CI.

- [ ] **5.2 Be able to explain every part**: `docs/NOTES.md` explains each phase and *why*
  each choice was made. Practise answering these out loud, in 1–2 minutes each:
  1. What is a diffusion model, and what does SDXL add?
  2. What is DreamBooth? Why the rare word "sks"? What is prior preservation for?
  3. What is LoRA, and why does it fit on a 16 GB GPU? (NOTES Phase 3 has the maths: r = 16.)
  4. What do fp16, gradient checkpointing and 8-bit Adam each save?
  5. Your 3 approaches: the trade-off of each (fidelity vs realism vs speed).
  6. Why DINO and not only CLIP for fidelity? (NOTES Phase 5: the clock scored CLIP-I 0.567
     against the vase photos but DINO only 0.028.)
  7. Why the holdout photos? (So you measure on images the model never trained on.)
  8. What went wrong, and what did you change? Good real stories from this project:
     - the blur check dropped every photo, so it was switched to a relative cutoff;
     - the duplicate check removed 18 of 20 vase views;
     - LPIPS couldn't load with new PyTorch, so diversity is measured with DINO;
     - the library API changes you hit on Colab.
  9. Ethics: why the watermark, the "AI-generated" metadata and the prompt filter?
  10. How would you make it faster, or serve 1,000 users? (SDXL Turbo or fewer steps,
      a queue, several GPU workers, caching LoRAs.)

- [ ] **5.3 Know your numbers**: the Phase 0 timing (28.3 s per image on a T4, 8.95 GB peak
  GPU memory), training minutes, final DINO scores. All of them are in `reports/` and NOTES.

---

## Part 6: Optional extras (only if you have time and GPU hours left)

| Extra | Why it's worth it | How |
|---|---|---|
| DreamBooth benchmark | Compare with a published paper | RUNBOOK "Optional extras", ~2 h GPU |
| Ablation (rank 8 vs 16, prior preservation on/off) | Shows you understand the settings, not just used them | notebook 02 part B, then generate + evaluate |
| Full evaluation (10 prompts × 4 seeds) | More reliable numbers | `python -m src.generate.run --product all --full` |
| GPU tests | Proves seeds are reproducible | notebook 03 cell 12 |
| One product photographed by you | Strongest "it works on real phone photos" story | add it to `data/products.yaml` without `source: abo`, put 15–20 photos in `data/products/<name>/raw/`, run the same steps |
| Docker | "Containerised the API" on the resume | install Docker Desktop; needs an NVIDIA GPU machine to *run*, but you can at least *build* it |

---

## Keep these rules (from your roadmap)

- **Never commit secrets.** Tokens go only in Colab secrets or `.env`. If a token ever
  appears on GitHub, delete it on huggingface.co / github.com straight away and make a new one.
- **Never commit big files.** Images, LoRAs and models stay on Drive and Hugging Face. A
  pre-commit check blocks files over 1 MB; if it complains, don't force it.
- **Never invent or round up numbers.** If a run failed, say so in NOTES. An honest
  "approach A failed on glass, here's why" impresses more than perfect-looking numbers.
- **Credit your data.** ABO (CC BY 4.0) and the DreamBooth dataset need attribution. It's
  already in `data/DATA_CARD.md` and `SOURCE.md`; keep it there.
