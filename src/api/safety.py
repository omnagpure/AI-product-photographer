"""Basic prompt filter: block people, violence and adult content.

Why no people: the tool makes product photos; generating faces/bodies invites
deepfake misuse and is out of scope. A word list is simple and transparent (easy
to test and explain); it is a first line of defence, not a guarantee.
"""

from __future__ import annotations

import re

BLOCKED = {
    "people": [
        "person",
        "people",
        "man",
        "men",
        "woman",
        "women",
        "girl",
        "boy",
        "child",
        "children",
        "kid",
        "baby",
        "face",
        "faces",
        "portrait",
        "model wearing",
        "human",
        "body",
        "hand",
        "hands",
        "selfie",
        "celebrity",
    ],
    "violence": [
        "gun",
        "weapon",
        "knife",
        "blood",
        "gore",
        "kill",
        "murder",
        "violence",
        "bomb",
        "explosion",
        "corpse",
    ],
    "adult": ["nude", "naked", "nsfw", "sexy", "erotic", "porn", "lingerie", "topless"],
}
_PATTERNS = {
    cat: re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    for cat, words in BLOCKED.items()
}


def check_prompt(prompt: str) -> tuple[bool, str | None]:
    """(allowed?, reason). Whole-word match, so "handle" or "manicure" are not blocked."""
    for cat, pat in _PATTERNS.items():
        m = pat.search(prompt)
        if m:
            return (
                False,
                f"prompt mentions '{m.group(0)}' ({cat}); this tool only makes product photos",
            )
    return True, None
