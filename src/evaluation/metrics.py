"""Phase 5 automatic metrics (the DreamBooth paper's protocol, plus diversity).

- DINO (DINOv2 features): cosine similarity of generated images to the real
  holdout photos. DINO is self-supervised to tell *instances* apart, so it drops
  when the product's shape/pattern changes -> main fidelity metric.
- CLIP-I: same with CLIP image features. CLIP is trained to match images with
  text, so it is more "semantic": any teal vase scores fairly high. That is why
  CLIP-I and DINO can disagree.
- CLIP-T: cosine similarity between the image and the prompt text (did it make the
  scene that was asked for?). The identifier is replaced by the class noun
  ("sks vase" -> "vase"), because CLIP has no idea what "sks" means.
- Diversity: mean (1 - DINO cosine similarity) between images of the same prompt
  (different seeds). Near 0 = copies = overfitting. (The roadmap named LPIPS; the
  torchmetrics LPIPS weights are an old pickle format that PyTorch >= 2.6 refuses to
  load safely, so the same idea is measured in DINO feature space instead.)

Embedders are injected, so the maths is tested on CPU with fakes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations

import numpy as np

Embedder = Callable[[Sequence], np.ndarray]  # list of PIL images -> (n, d) array


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, m) matrix of cosine similarities between rows of a and rows of b."""
    return normalize(a) @ normalize(b).T


def mean_similarity(gen_emb: np.ndarray, ref_emb: np.ndarray) -> float:
    """Average over every (generated, real) pair (as in the DreamBooth paper)."""
    return float(cosine_matrix(gen_emb, ref_emb).mean())


def mean_pairwise_distance(items: Sequence, distance: Callable) -> float:
    pairs = list(combinations(range(len(items)), 2))
    if not pairs:
        return float("nan")
    return float(np.mean([distance(items[i], items[j]) for i, j in pairs]))


def diversity(emb: np.ndarray) -> float:
    """Mean pairwise (1 - cosine similarity) between the images of one prompt."""
    n = len(emb)
    if n < 2:
        return float("nan")
    sim = cosine_matrix(emb, emb)
    return float(np.mean([1 - sim[i, j] for i, j in combinations(range(n), 2)]))


def clip_t_prompt(prompt: str, token: str = "sks") -> str:
    return prompt.replace(f"{token} ", "")


def _as_features(out):
    """transformers < 5 returns a tensor from get_*_features; 5.x returns an output
    object whose `pooler_output` is the projected embedding (512-d for ViT-B/32)."""
    return out if hasattr(out, "float") else out.pooler_output


# ---------------------------------------------------------------------------
# Real models (GPU or CPU; downloaded on first use)
# ---------------------------------------------------------------------------
class Models:
    """Lazily loaded CLIP and DINOv2, kept in memory for a whole evaluation."""

    def __init__(self, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._clip = self._dino = None

    def _load_clip(self):
        if self._clip is None:
            from transformers import CLIPModel, CLIPProcessor

            from src.config import CLIP_MODEL_ID

            self._clip = (
                CLIPModel.from_pretrained(CLIP_MODEL_ID).to(self.device).eval(),
                CLIPProcessor.from_pretrained(CLIP_MODEL_ID),
            )
        return self._clip

    def clip_image(self, images) -> np.ndarray:
        model, proc = self._load_clip()
        with self.torch.no_grad():
            inp = proc(images=[i.convert("RGB") for i in images], return_tensors="pt")
            feats = model.get_image_features(pixel_values=inp["pixel_values"].to(self.device))
        return _as_features(feats).float().cpu().numpy()

    def clip_text(self, texts) -> np.ndarray:
        model, proc = self._load_clip()
        with self.torch.no_grad():
            inp = proc(text=list(texts), return_tensors="pt", padding=True, truncation=True)
            feats = model.get_text_features(**{k: v.to(self.device) for k, v in inp.items()})
        return _as_features(feats).float().cpu().numpy()

    def dino(self, images) -> np.ndarray:
        if self._dino is None:
            from transformers import AutoImageProcessor, AutoModel

            from src.config import DINO_MODEL_ID

            self._dino = (
                AutoModel.from_pretrained(DINO_MODEL_ID).to(self.device).eval(),
                AutoImageProcessor.from_pretrained(DINO_MODEL_ID),
            )
        model, proc = self._dino
        with self.torch.no_grad():
            inp = proc(images=[i.convert("RGB") for i in images], return_tensors="pt")
            out = model(pixel_values=inp["pixel_values"].to(self.device))
        return out.last_hidden_state[:, 0].float().cpu().numpy()  # CLS token = global feature


def score_group(
    images: Sequence,
    prompt: str,
    holdout: Sequence,
    image_embedders: dict[str, Embedder],
    text_embed: Callable[[list[str]], np.ndarray],
    clip_image: Embedder,
    diversity_embed: Embedder | None = None,
) -> dict[str, float]:
    """All metrics for the images of one (approach, product, prompt)."""
    out = {}
    for name, embed in image_embedders.items():  # "dino", "clip_i"
        out[name] = mean_similarity(embed(images), embed(holdout))
    out["clip_t"] = float(
        cosine_matrix(clip_image(images), text_embed([clip_t_prompt(prompt)])).mean()
    )
    if diversity_embed is not None:
        out["diversity"] = diversity(diversity_embed(images))
    return out
