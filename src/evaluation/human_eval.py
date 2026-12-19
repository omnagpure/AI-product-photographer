"""Blind human preference survey: build pairs, then score the answers.

1. `python -m src.evaluation.human_eval build` -> reports/human_eval/pairs.csv plus
   pair images (left/right side by side, approach hidden, order randomised with a
   fixed seed). Put the images in a Google Form with two questions per pair:
   "Which looks more like the real product?" and "Which would you use in a listing?"
2. Export answers as CSV (columns: pair_id, fidelity, listing; values "left"/"right")
   to reports/human_eval/responses.csv.
3. `python -m src.evaluation.human_eval score` -> win rate per approach =
   wins / comparisons it appeared in -> reports/human_eval_winrates.json.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from PIL import Image

from src.config import GENERATED_DIR, REPORTS_DIR


def build_pairs(records: list[dict], n_pairs: int = 30, seed: int = 42) -> list[dict]:
    """Pairs of different approaches for the same product + prompt + seed."""
    by_key = defaultdict(dict)
    for r in records:
        by_key[(r["product"], r["prompt_id"], r["seed"])][r["approach"]] = r
    candidates = []
    for key, apps in sorted(by_key.items()):
        for a, b in combinations(sorted(apps), 2):
            candidates.append((key, a, b))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    pairs = []
    for i, (key, a, b) in enumerate(candidates[:n_pairs]):
        left, right = (a, b) if rng.random() < 0.5 else (b, a)  # hide which is which
        pairs.append(
            {
                "pair_id": i + 1,
                "product": key[0],
                "prompt_id": key[1],
                "seed": key[2],
                "left": left,
                "right": right,
            }
        )
    return pairs


def win_rates(pairs: list[dict], responses: list[dict]) -> dict[str, dict[str, float]]:
    """Per approach: share of its comparisons it won, for each question."""
    by_id = {int(p["pair_id"]): p for p in pairs}
    wins = defaultdict(lambda: defaultdict(int))
    seen = defaultdict(lambda: defaultdict(int))
    for resp in responses:
        p = by_id[int(resp["pair_id"])]
        for q in ("fidelity", "listing"):
            choice = resp[q].strip().lower()
            if choice not in ("left", "right"):
                continue
            winner = p[choice]
            for side in ("left", "right"):
                seen[p[side]][q] += 1
            wins[winner][q] += 1
    return {
        a: {q: wins[a][q] / seen[a][q] if seen[a][q] else 0.0 for q in ("fidelity", "listing")}
        for a in sorted(seen)
    }


def write_pair_images(pairs: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in pairs:
        imgs = [
            Image.open(GENERATED_DIR / p[s] / p["product"] / f"{p['prompt_id']}_s{p['seed']}.png")
            .convert("RGB")
            .resize((512, 512))
            for s in ("left", "right")
        ]
        pair = Image.new("RGB", (1040, 512), "white")
        pair.paste(imgs[0], (0, 0))
        pair.paste(imgs[1], (528, 0))
        pair.save(out_dir / f"pair_{p['pair_id']:02d}.jpg", quality=85)


def main(argv: list[str] | None = None) -> None:
    cmd = (argv or sys.argv[1:] or ["build"])[0]
    out = REPORTS_DIR / "human_eval"
    if cmd == "build":
        from src.evaluation.evaluate import read_manifest

        pairs = build_pairs(read_manifest())
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "pairs.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pairs[0]))
            w.writeheader()
            w.writerows(pairs)
        write_pair_images(pairs, out / "images")
        print(f"{len(pairs)} pairs -> {out}")
    elif cmd == "score":
        pairs = list(csv.DictReader(open(out / "pairs.csv", encoding="utf-8")))
        responses = list(csv.DictReader(open(out / "responses.csv", encoding="utf-8")))
        rates = win_rates(pairs, responses)
        (REPORTS_DIR / "human_eval_winrates.json").write_text(json.dumps(rates, indent=2))
        print(json.dumps(rates, indent=2))


if __name__ == "__main__":
    main()
