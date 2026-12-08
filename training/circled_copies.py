"""Synthetic circled LED/diode copies for the TRAIN split only (ADR-0012).

Some drawers (and UK school symbol sheets, where the circle is an accepted option) draw a
diode or LED inside a circle. CGHD v14 train has about 11 such LEDs from 3 drawings, while
its circled symbols are mostly transistors, which map to `other`; the detector therefore
calls circled LEDs `other` (val: 6 of 60 LEDs, scores 0.81-0.90).

For every train image with a `led` box, and a seeded sample of images with a `diode` box
but no LED, this writes one extra copy in which some of those symbols get a hand-drawn
circle in the image's own ink colour and stroke width. The circled box grows to include
the circle, as CGHD labels circled symbols. Originals are kept; val and test are never
touched, so dev metrics still measure real drawings only.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

SUFFIX = "_circ"
PixelBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class CircledCopies:
    every_image_with: str  # each train image with this class gets one copy
    plus_images_with: str  # ... plus `plus_count` seeded images that have this class only
    plus_count: int
    circle_classes: tuple[str, ...]  # classes that may be circled in a copy
    p_circle: float  # chance that each such box is circled (at least one always is)


def load_circled_copies(path: Path) -> CircledCopies | None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw = data.get("circled_copies")
    if not raw:
        return None
    classes = [str(c) for c in data["v1_classes"]]
    rule = CircledCopies(
        str(raw["every_image_with"]),
        str(raw["plus_images_with"]),
        int(raw["plus_count"]),
        tuple(str(c) for c in raw["circle_classes"]),
        float(raw["p_circle"]),
    )
    for c in (rule.every_image_with, rule.plus_images_with, *rule.circle_classes):
        if c not in classes:
            raise ValueError(f"circled_copies class {c!r} is not in v1_classes")
    if not 0 < rule.p_circle <= 1:
        raise ValueError(f"circled_copies p_circle must be in (0, 1], got {rule.p_circle}")
    if rule.plus_count < 0:
        raise ValueError("circled_copies plus_count must be >= 0")
    return rule


def _ink(crop: np.ndarray) -> tuple[tuple[int, int, int], int]:
    """Ink colour (median of dark pixels) and stroke width (median ink run length) of a crop."""
    gray = crop.mean(axis=2)
    paper, dark = np.percentile(gray, 90), np.percentile(gray, 5)
    mask = gray < (paper + dark) / 2
    if paper - dark < 25 or mask.sum() < 4:  # no visible ink: dark grey, thin line
        return (40, 40, 40), max(1, round(min(crop.shape[:2]) / 25))
    colour = tuple(int(v) for v in np.median(crop[mask], axis=0))
    medians = []
    for m in (mask, mask.T):
        runs: list[int] = []
        for row in m:
            edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
            runs.extend((edges[1::2] - edges[::2]).tolist())
        if runs:
            medians.append(float(np.median(runs)))
    width = round(min(medians)) if medians else 1
    return (colour[0], colour[1], colour[2]), int(
        min(max(width, 1), max(1, min(crop.shape[:2]) // 10))
    )


def draw_circle(img: Image.Image, box: PixelBox, rng: random.Random) -> PixelBox:
    """Draw a hand-drawn-looking circle around `box` (pixels) and return the grown box."""
    x1, y1, x2, y2 = box
    w, h = img.size
    crop = np.asarray(
        img.crop((int(x1), int(y1), max(int(x2), int(x1) + 1), max(int(y2), int(y1) + 1)))
    )
    colour, width = _ink(crop.reshape(crop.shape[0], crop.shape[1], -1)[..., :3])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r = 0.5 * max(x2 - x1, y2 - y1) * rng.uniform(1.1, 1.3)  # clear of the symbol's tips
    ax, ay = r * rng.uniform(0.95, 1.05), r * rng.uniform(0.95, 1.05)
    tilt, start = rng.uniform(0, math.pi), rng.uniform(0, 2 * math.pi)
    sweep = 2 * math.pi + rng.uniform(-0.25, 0.3)  # a small gap or overlap, as by hand
    p1, p2 = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
    pts = []
    for i in range(97):
        t = start + sweep * i / 96
        k = 1 + 0.025 * math.sin(2 * t + p1) + 0.015 * math.sin(3 * t + p2) + rng.gauss(0, 0.003)
        ex, ey = ax * k * math.cos(t), ay * k * math.sin(t)
        pts.append(
            (
                cx + ex * math.cos(tilt) - ey * math.sin(tilt),
                cy + ex * math.sin(tilt) + ey * math.cos(tilt),
            )
        )
    ImageDraw.Draw(img).line(pts, fill=colour, width=width, joint="curve")
    pad = width / 2
    return (
        max(0.0, min(x1, min(p[0] for p in pts) - pad)),
        max(0.0, min(y1, min(p[1] for p in pts) - pad)),
        min(float(w), max(x2, max(p[0] for p in pts) + pad)),
        min(float(h), max(y2, max(p[1] for p in pts) + pad)),
    )


def _read_labels(path: Path) -> list[list[float]]:
    return [
        [float(v) for v in ln.split()]
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def add_circled_copies(
    split_dir: Path, classes: list[str], rule: CircledCopies, seed: int
) -> dict[str, Any]:
    """Write circled copies into <split_dir>/{images,labels}/train. Returns manifest counts."""
    images, labels = split_dir / "images" / "train", split_dir / "labels" / "train"
    every, plus = classes.index(rule.every_image_with), classes.index(rule.plus_images_with)
    circle_ids = {classes.index(c) for c in rule.circle_classes}
    rng = random.Random(seed)
    chosen, plus_pool = [], []
    for lab in sorted(labels.glob("*.txt")):
        if lab.stem.endswith(SUFFIX):
            continue
        ids = {int(r[0]) for r in _read_labels(lab)}
        if every in ids:
            chosen.append(lab)
        elif plus in ids:
            plus_pool.append(lab)
    chosen += sorted(rng.sample(plus_pool, min(rule.plus_count, len(plus_pool))))
    by_stem = {p.stem: p for p in images.iterdir()}
    circled: Counter[str] = Counter()
    for lab in chosen:
        img_path = by_stem[lab.stem]
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")  # labels follow EXIF
        w, h = img.size
        rows = _read_labels(lab)
        cand = [i for i, r in enumerate(rows) if int(r[0]) in circle_ids]
        pick = [i for i in cand if rng.random() < rule.p_circle]
        if not pick:
            first = [i for i in cand if int(rows[i][0]) == every] or cand
            pick = [rng.choice(first)]
        for i in pick:
            c, bx, by, bw, bh = rows[i]
            x1, y1, x2, y2 = draw_circle(
                img,
                ((bx - bw / 2) * w, (by - bh / 2) * h, (bx + bw / 2) * w, (by + bh / 2) * h),
                rng,
            )
            rows[i] = [c, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
            circled[classes[int(c)]] += 1
        img.save(images / f"{lab.stem}{SUFFIX}.jpg", quality=92)  # rotated pixels, no EXIF
        (labels / f"{lab.stem}{SUFFIX}.txt").write_text(
            "".join(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n" for r in rows),
            encoding="utf-8",
        )
    return {"images": len(chosen), "boxes_circled": dict(sorted(circled.items()))}
