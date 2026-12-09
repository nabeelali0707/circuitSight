"""Export full-resolution crops of look-alike symbols for the second-look classifier (ADR-0013).

Same CGHD source, class map, containment rule (ADR-0011) and drafter split as `convert_cghd.py`,
so a crop is in train, val or test exactly when its photo is in that YOLO split. Training uses
train only; val is the dev measure; test is never touched here.

Output: one `.npz` per split with `x` (N, S, S, 3) uint8 crops cut from the upright original
photo (EXIF applied, like Ultralytics), `y` (class names), `key` (photo key), `drafter`,
`rot` (CGHD rotation in degrees, NaN if absent) and `box` (x1, y1, x2, y2 in photo pixels).
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.convert_cghd import (  # noqa: E402
    CLASS_MAP,
    SPLITS,
    assign_splits,
    collect,
    contained_overrides,
    global_seed,
    load_class_map,
    load_contained_remaps,
)

FAMILIES: dict[str, list[str]] = {
    "led_diode": ["led", "diode"],
    "cap_pol": ["capacitor", "capacitor_polarized"],
    "battery_cap": ["battery", "capacitor"],
    # LED / diode / none: `none` is a seeded sample of crops of other symbols, so the classifier
    # can reject false proposals (junction, text and crossover boxes are not sampled).
    "led_diode_none": ["led", "diode"],
}
NONE_FROM = {
    "resistor",
    "dc_source",
    "battery",
    "switch",
    "lamp",
    "capacitor",
    "capacitor_polarized",
    "ground",
    "other",
}
NONE_KEEP = {"train": 0.10, "val": 0.10, "test": 0.0}


def rotations(xml: Path) -> list[float]:
    """Rotation per box, aligned with `parse_voc` (objects without a name or box are skipped)."""
    out: list[float] = []
    for obj in ET.parse(xml).getroot().iter("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if not name or bb is None:
            continue
        r = bb.findtext("rotation")
        out.append(float(r) if r not in (None, "") else float("nan"))
    return out


def square_crop(img: Image.Image, box: tuple[float, float, float, float], pad: float, size: int):
    """Square crop around the box centre (side = longest side * (1 + 2 pad)), resized to size."""
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(side / 2, 8.0)
    c = img.crop(
        (int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half)))
    )
    return np.asarray(c.resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint8)


def export(
    src: Path,
    out: Path,
    classes_wanted: list[str],
    size: int = 96,
    pad: float = 0.25,
    with_none: bool = False,
    seed: int = 1234,
) -> dict[str, dict[str, int]]:
    classes, cmap = load_class_map(CLASS_MAP)
    rules = load_contained_remaps(CLASS_MAP)
    items, _ = collect(src)
    splits, _ = assign_splits(items, global_seed())
    rng = np.random.default_rng(seed)
    data: dict[str, dict[str, list]] = {
        s: {"x": [], "y": [], "key": [], "drafter": [], "rot": [], "box": []} for s in SPLITS
    }
    for it in items:
        ov = contained_overrides(it, rules)

        def v1(i: int) -> str:
            return ov.get(i) or cmap.get(it.boxes[i].name, "other")

        sp = splits[it.key]
        picks = [
            i
            for i in range(len(it.boxes))
            if v1(i) in classes_wanted
            or (with_none and v1(i) in NONE_FROM and rng.random() < NONE_KEEP[sp])
        ]
        if not picks:
            continue
        rots = rotations(it.xml)
        with Image.open(it.image) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
        for i in picks:
            b = it.boxes[i]
            box = (
                max(0.0, b.x1),
                max(0.0, b.y1),
                min(float(img.width), b.x2),
                min(float(img.height), b.y2),
            )
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                continue
            d = data[splits[it.key]]
            d["x"].append(square_crop(img, box, pad, size))
            d["y"].append(v1(i) if v1(i) in classes_wanted else "none")
            d["key"].append(it.key)
            d["drafter"].append(it.drafter or "")
            d["rot"].append(rots[i] if i < len(rots) else float("nan"))
            d["box"].append(box)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    for s in SPLITS:
        d = data[s]
        np.savez_compressed(
            out / f"{s}.npz",
            x=np.stack(d["x"]) if d["x"] else np.zeros((0, size, size, 3), np.uint8),
            y=np.array(d["y"]),
            key=np.array(d["key"]),
            drafter=np.array(d["drafter"]),
            rot=np.array(d["rot"], dtype=np.float32),
            box=np.array(d["box"], dtype=np.float32),
        )
        counts[s] = {c: d["y"].count(c) for c in [*classes_wanted, "none"]}
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "data" / "raw" / "cghd")
    ap.add_argument("--family", choices=sorted(FAMILIES), default="led_diode")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--size", type=int, default=96)
    a = ap.parse_args(argv)
    out = a.out or ROOT / "data" / f"second_look_{a.family}"
    print(export(a.src, out, FAMILIES[a.family], a.size, with_none=a.family == "led_diode_none"))


if __name__ == "__main__":
    main()
