# AI Product Photographer

Turn 10–20 phone photos of a product into studio-quality marketing images by fine-tuning
Stable Diffusion XL with DreamBooth + LoRA, and compare three generation approaches
(full DreamBooth, cut-out + inpainting, hybrid LoRA + ControlNet + paste-back).

> 🚧 Work in progress — currently at **Phase 0 (setup)**. Results, demo link and numbers will be
> added only from saved runs in `reports/` / MLflow.

## Quick start

```bash
# Local (CPU): tests and linting
pip install -r requirements-dev.txt
pre-commit install
make test        # or: python -m pytest -m "not gpu" -q
```

**GPU (Google Colab, T4):** open `notebooks/00_setup_colab.ipynb`, set `REPO_URL`, add your
Hugging Face token as the Colab secret `HF_TOKEN`, and run all cells. It generates one SDXL image
and saves the measured load time, seconds per image and peak GPU memory.

## Project layout

See `docs/NOTES.md` for what each phase built and why, and `docs/LICENSES.md` for model licences.

## Responsible use

Use only products you own or may show. No people in prompts. Outputs will be watermarked as
AI-generated (Phase 6). Generated images may not match the real product exactly — check before listing.
