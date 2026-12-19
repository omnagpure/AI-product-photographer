"""Text legibility: does the generated image still show the product's printed text?

Diffusion models often garble small text ("De PARIS" -> "De PAIRS"). For products whose
text we know (`expected_text` in data/products.yaml or data/benchmark.yaml) we run OCR on
each generated image and measure the share of expected words it can read back.

    score = (# expected words matched by some OCR word) / (# expected words)

A word "matches" if the strings are at least 80% similar (difflib ratio, case-ignored),
so one OCR misread letter is not punished but a garbled word is. 1.0 = all text legible.
OCR: RapidOCR (Apache-2.0), PaddleOCR models on onnxruntime, CPU is fine (~2 s/image).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from difflib import SequenceMatcher

MATCH_THRESHOLD = 0.8


def words(text: str) -> list[str]:
    """Split into lowercase alphanumeric words: "De PARIS, 1965" -> ["de", "paris", "1965"]."""
    return re.findall(r"[a-z0-9]+", text.lower())


def word_matches(expected: str, found: Iterable[str], threshold: float = MATCH_THRESHOLD) -> bool:
    return any(SequenceMatcher(None, expected, f).ratio() >= threshold for f in found)


def legibility(expected_text: str, ocr_texts: Iterable[str]) -> float:
    exp = words(expected_text)
    if not exp:
        return float("nan")
    found = [w for t in ocr_texts for w in words(t)]
    return sum(word_matches(e, found) for e in exp) / len(exp)


def make_ocr() -> Callable:
    """Return ocr(image) -> list of text strings found in the image."""
    import numpy as np
    from rapidocr import RapidOCR

    engine = RapidOCR()

    def ocr(image) -> list[str]:
        result = engine(np.asarray(image.convert("RGB")))
        return list(result.txts or [])

    return ocr


def score_images(images, expected_text: str, ocr: Callable) -> float:
    """Mean legibility over a group of images (one prompt, several seeds)."""
    scores = [legibility(expected_text, ocr(im)) for im in images]
    return sum(scores) / len(scores) if scores else float("nan")
