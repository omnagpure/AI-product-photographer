"""Step 3 of data prep: auto-caption training photos, then rewrite captions into
DreamBooth form: "a photo of sks bottle on a wooden desk".

Why this form: the identifier token ("sks", rare in the model's vocabulary) plus
the class noun ("bottle") is what the LoRA learns to mean *this* product. The
rest of the caption describes the scene, so the model attributes the table or
background to the scene words, not to "sks bottle". That stops the background
leaking into the product concept.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from PIL import Image

Captioner = Callable[[Image.Image], str]

# Words that start the "where is it" part of a BLIP caption.
SCENE_PREPOSITIONS = ("on", "in", "next to", "against", "near", "beside", "under", "in front of")


def make_blip_captioner(model_id: str, device: str | None = None) -> Captioner:
    """BLIP image-captioning model (built into transformers, no remote code)."""
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def caption(img: Image.Image) -> str:
        inputs = processor(images=img.convert("RGB"), return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=40, num_beams=3)  # beams: fixed output
        return processor.decode(out[0], skip_special_tokens=True).strip()

    return caption


def extract_scene(raw_caption: str) -> str:
    """Return the scene part of a caption, starting at the first preposition.

    "a silver water bottle sitting on a wooden table" -> "on a wooden table".
    Returns "" if the caption has no scene (e.g. "a water bottle").
    """
    text = raw_caption.lower().strip().rstrip(".")
    # Longest prepositions first so "in front of" wins over "in".
    preps = sorted(SCENE_PREPOSITIONS, key=len, reverse=True)
    pattern = r"\b(" + "|".join(re.escape(p) for p in preps) + r")\b"
    for match in re.finditer(pattern, text):
        # "drips on it" describes the product, not where it is: skip a preposition
        # followed by a pronoun and keep looking.
        if re.match(r"(it|them|this|that|top)\b", text[match.end() :].strip()):
            continue
        return text[match.start() :].strip()
    return ""


def dreambooth_caption(
    raw_caption: str, token: str, class_noun: str, scene: str | None = None
) -> str:
    """Build "a photo of <token> <class_noun> [scene]".

    `scene` overrides the auto-extracted one: used when the true setting is known
    (e.g. every ABO studio shot is "on a white background").
    """
    scene = scene if scene is not None else extract_scene(raw_caption)
    base = f"a photo of {token} {class_noun}"
    return f"{base} {scene}" if scene else base


def caption_folder(
    train_dir: Path,
    captioner: Captioner,
    token: str,
    class_noun: str,
    overwrite: bool = False,
    scene: str | None = None,
) -> dict[str, dict[str, str]]:
    """Write <image>.txt next to every training PNG.

    Existing .txt files are kept unless overwrite=True, so hand-edited captions
    are never lost when the step is re-run.
    """
    results = {}
    # Remove captions whose image was dropped on a re-run (blurry/duplicate/holdout).
    for txt in Path(train_dir).glob("*.txt"):
        if not txt.with_suffix(".png").exists():
            txt.unlink()
    for img_path in sorted(Path(train_dir).glob("*.png")):
        txt = img_path.with_suffix(".txt")
        if txt.exists() and not overwrite:
            results[img_path.name] = {"raw": None, "caption": txt.read_text(encoding="utf-8")}
            continue
        raw = captioner(Image.open(img_path))
        cap = dreambooth_caption(raw, token, class_noun, scene)
        txt.write_text(cap, encoding="utf-8")
        results[img_path.name] = {"raw": raw, "caption": cap}
    return results


def validate_captions(train_dir: Path, token: str) -> list[str]:
    """Problems found: images without a caption, or captions missing the token."""
    problems = []
    for img_path in sorted(Path(train_dir).glob("*.png")):
        txt = img_path.with_suffix(".txt")
        if not txt.exists():
            problems.append(f"{img_path.name}: no caption file")
        elif not re.search(rf"\b{re.escape(token)}\b", txt.read_text(encoding="utf-8")):
            problems.append(f"{img_path.name}: caption missing identifier '{token}'")
    return problems
