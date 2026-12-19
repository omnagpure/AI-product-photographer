"""Gradio demo.

Two modes, picked automatically:
- **Gallery** (no GPU, e.g. a free CPU Hugging Face Space): browse pre-generated
  results for every product/approach/prompt, the A/B/C comparison and the results
  table. Needs only gradio + pillow + pyyaml and the files under GALLERY_DIR.
- **Live** (GPU, e.g. Colab with share=True): also generate new images.

Run: `make demo` (or `python app/gradio_app.py`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GALLERY_DIR = Path(os.environ.get("GALLERY_DIR", HERE / "gallery"))
RESULTS_MD = GALLERY_DIR / "results.md"
APPROACHES = {
    "baseline": "Baseline (no fine-tuning)",
    "A": "A: DreamBooth LoRA",
    "B": "B: Cut-out + inpainting",
    "C": "C: Hybrid",
}
DISCLAIMER = (
    "AI-generated images, marked with an invisible watermark and metadata. They may not "
    "match the real product exactly: check before using them in a listing. "
    "Product photos: Amazon Berkeley Objects (CC BY 4.0)."
)


def gallery_products() -> list[str]:
    return sorted(p.name for p in GALLERY_DIR.glob("*") if p.is_dir())


def gallery_prompts(product: str) -> list[str]:
    files = (GALLERY_DIR / product).glob("*__*.jpg")
    return sorted({f.stem.split("__", 1)[1] for f in files})


def compare(product: str, prompt_id: str):
    """[(image, caption)] for the real photo + each approach, same prompt and seed."""
    items = []
    real = GALLERY_DIR / product / "real.jpg"
    if real.exists():
        items.append((str(real), "Real product photo (holdout)"))
    for key, name in APPROACHES.items():
        f = GALLERY_DIR / product / f"{key}__{prompt_id}.jpg"
        if f.exists():
            items.append((str(f), name))
    return items


def build_live_tab():
    """Only when a GPU and the project code are available."""
    import gradio as gr

    sys.path.insert(0, str(HERE.parent))
    from src.api.safety import check_prompt
    from src.api.service import GenerationService

    service = GenerationService(hf_user=os.environ.get("HF_USER")).load()

    def run(product, approach, scene, seed, n):
        ok, reason = check_prompt(scene)
        if not ok:
            raise gr.Error(reason)
        prompt = service.build_prompt(product, approach, scene)
        seeds = [int(seed) + i for i in range(int(n))]
        images, seconds, _ = service.generate(product, approach, prompt, seeds)
        return images, f"{seconds} s for {len(images)} image(s) — prompt: {prompt}"

    with gr.Tab("Generate (live)"):
        with gr.Row():
            product = gr.Dropdown(
                sorted(service.products), value=sorted(service.products)[0], label="Product"
            )
            approach = gr.Radio(["A", "B", "C"], value="C", label="Approach")
        scene = gr.Textbox("on a marble table, morning sunlight, minimal style", label="Scene")
        with gr.Row():
            seed = gr.Number(42, label="Seed", precision=0)
            n = gr.Slider(1, 4, 1, step=1, label="Images")
        out = gr.Gallery(label="Results", columns=2)
        info = gr.Markdown()
        gr.Button("Generate", variant="primary").click(
            run, [product, approach, scene, seed, n], [out, info]
        )


def build_app(live: bool = False):
    import gradio as gr  # imported here so the gallery helpers work without gradio

    products = gallery_products()
    with gr.Blocks(title="AI Product Photographer") as demo:
        gr.Markdown(
            "# AI Product Photographer\nStudio marketing images from a handful of product "
            "photos: SDXL + DreamBooth LoRA, compared with cut-out inpainting and a hybrid "
            "(LoRA + ControlNet + real-pixel paste-back)."
        )
        if products:
            with gr.Tab("Compare approaches"):
                with gr.Row():
                    prod = gr.Dropdown(products, value=products[0], label="Product")
                    first = gallery_prompts(products[0])
                    prm = gr.Dropdown(first, value=first[0] if first else None, label="Scene")
                gal = gr.Gallery(label="Same prompt and seed", columns=5, height="auto")
                prod.change(
                    lambda p: gr.Dropdown(
                        choices=gallery_prompts(p), value=(gallery_prompts(p) or [None])[0]
                    ),
                    prod,
                    prm,
                )
                prm.change(compare, [prod, prm], gal)
                demo.load(compare, [prod, prm], gal)
        if RESULTS_MD.exists():
            with gr.Tab("Results"):
                gr.Markdown(RESULTS_MD.read_text(encoding="utf-8").split("## Grids")[0])
        if live:
            build_live_tab()
        if not products and not live:
            gr.Markdown("_No gallery yet: run the generation notebook, then deploy._")
        gr.Markdown(f"<small>{DISCLAIMER}</small>")
    return demo


def has_gpu() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    live = os.environ.get("LIVE", "auto")
    use_live = has_gpu() if live == "auto" else live == "1"
    build_app(live=use_live).launch(share=os.environ.get("SHARE") == "1")
