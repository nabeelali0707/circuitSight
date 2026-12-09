"""Repeat train images that contain rare classes (ADR-0014). Train split only.

`oversample: {classes: [led], extra_copies: 1}` in class_map.yaml writes `extra_copies` plain
copies of every train image that has a box of one of those classes (same labels, new file name
`<stem>_dupN`). The model then sees those drawings more often per epoch while mosaic and the
other augmentations still vary them. Val and test are never touched.
"""

from __future__ import annotations

import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SUFFIX = "_dup"


@dataclass(frozen=True)
class Oversample:
    classes: tuple[str, ...]
    extra_copies: int


def load_oversample(path: Path) -> Oversample | None:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("oversample")
    if not raw:
        return None
    classes = tuple(str(c) for c in raw["classes"])
    unknown = set(classes) - {str(c) for c in data["v1_classes"]}
    if unknown:
        raise ValueError(f"oversample classes not in v1_classes: {sorted(unknown)}")
    n = int(raw["extra_copies"])
    if not 1 <= n <= 4:
        raise ValueError("oversample.extra_copies must be 1..4")
    return Oversample(classes, n)


def add_oversampled_copies(out: Path, classes: list[str], rule: Oversample) -> dict[str, Any]:
    wanted = {classes.index(c) for c in rule.classes}
    images = 0
    boxes: Counter[str] = Counter()
    for lab in sorted((out / "labels" / "train").glob("*.txt")):
        if lab.stem.endswith(tuple(f"{SUFFIX}{i}" for i in range(1, 5))):
            continue
        lines = [ln for ln in lab.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not any(int(ln.split()[0]) in wanted for ln in lines):
            continue
        img = next(iter((out / "images" / "train").glob(lab.stem + ".*")), None)
        if img is None:
            continue
        for i in range(1, rule.extra_copies + 1):
            stem = f"{lab.stem}{SUFFIX}{i}"
            shutil.copy2(img, out / "images" / "train" / f"{stem}{img.suffix}")
            shutil.copy2(lab, out / "labels" / "train" / f"{stem}.txt")
            images += 1
            for ln in lines:
                boxes[classes[int(ln.split()[0])]] += 1
    return {"images": images, "boxes_extra": dict(boxes)}
