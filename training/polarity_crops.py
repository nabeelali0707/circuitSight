"""Export polarity crops with exact direction labels from CGHD rotation (B3, ADR-0015).

CGHD stores each symbol's rotation in degrees, counter-clockwise from its canonical drawing.
Checked by eye on diodes, LEDs, batteries and polarized capacitors: at 0 the diode points right
(cathode right), the battery has "+" on the left (negative right), and 90 turns the symbol
counter-clockwise (diode points up). So for every class here the negative/cathode side is
right at 0 and 270, left at 90 and 180 once the crop is axis-normalised the way the pipeline does
it (a vertical symbol is transposed: top becomes left).

Same drafter split as `convert_cghd.py` (explicit `split_drafters`, ADR-0014). Each photo is
shrunk to at most 1600 px on the long side and binarised with the pipeline's own functions, so
the geometry baseline sees what the app sees. The baseline is computed here, at export time,
with the ground-truth axis, so only the polarity decision is compared.

Output `<out>/<split>.npz`: x (N,64,64,3) axis-normalised RGB, y (0 cathode left, 1 cathode
right), cls, drafter, key, rot, geo_side (-1 unsure, 0 left, 1 right), geo_conf, axis_ok.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps" / "api"))

from app.perception.polarity import (  # noqa: E402
    choose_axis,
    geometry_vote,
    normalized_crop,
    normalized_rgb_crop,
)
from app.perception.preprocess import binarize, correct_illumination  # noqa: E402

from training.convert_cghd import (  # noqa: E402
    CLASS_MAP,
    SPLITS,
    assign_splits,
    collect,
    contained_overrides,
    global_seed,
    load_class_map,
    load_contained_remaps,
    load_split_drafters,
)
from training.second_look_crops import rotations  # noqa: E402

CLASSES = ["led", "diode", "battery", "capacitor_polarized"]
KIND = {"led": "led", "diode": "diode", "battery": "battery", "capacitor_polarized": "capacitor"}
MAX_SIDE = 1600
SIZE = 64
BAND = 12
SNAP_TOL = 20.0  # keep symbols within this many degrees of a multiple of 90


def label_from_rotation(rot: float) -> tuple[str, int] | None:
    """(axis, cathode side 0=left 1=right) or None if the symbol is not near-axis-aligned."""
    r = rot % 360
    k = round(r / 90) % 4
    if abs(((r - 90 * round(r / 90)) + 180) % 360 - 180) > SNAP_TOL:
        return None
    axis = "horizontal" if k in (0, 2) else "vertical"
    return axis, (1 if k in (0, 3) else 0)


def export(src: Path, out: Path) -> dict[str, dict[str, int]]:
    classes, cmap = load_class_map(CLASS_MAP)
    rules = load_contained_remaps(CLASS_MAP)
    items, _ = collect(src)
    splits, _ = assign_splits(items, global_seed(), explicit=load_split_drafters(CLASS_MAP))
    cols = ("x", "y", "cls", "drafter", "key", "rot", "geo_side", "geo_conf", "axis_ok")
    data: dict[str, dict[str, list]] = {s: {c: [] for c in cols} for s in SPLITS}
    for it in items:
        ov = contained_overrides(it, rules)

        def v1(i: int, it=it, ov=ov) -> str:
            return ov.get(i) or cmap.get(it.boxes[i].name, "other")

        picks = [i for i in range(len(it.boxes)) if v1(i) in CLASSES]
        if not picks:
            continue
        rots = rotations(it.xml)
        with Image.open(it.image) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
        s = min(1.0, MAX_SIDE / max(img.size))
        if s < 1.0:
            img = img.resize(
                (round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS
            )
        rgb = np.asarray(img, dtype=np.uint8)
        gray = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
        ink = binarize(correct_illumination(gray))
        for i in picks:
            rot = rots[i] if i < len(rots) else float("nan")
            lab = None if np.isnan(rot) else label_from_rotation(float(rot))
            if lab is None:
                continue
            axis, side = lab
            b = it.boxes[i]
            box = (b.x1 * s, b.y1 * s, b.x2 * s, b.y2 * s)
            if box[2] - box[0] < 6 or box[3] - box[1] < 6:
                continue
            cls = v1(i)
            vote = geometry_vote(KIND[cls], normalized_crop(ink, box, axis))
            crop = normalized_rgb_crop(rgb, box, axis)
            if crop.size == 0:
                continue
            d = data[splits[it.key]]
            d["x"].append(cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
            d["y"].append(side)
            d["cls"].append(cls)
            d["drafter"].append(it.drafter or "")
            d["key"].append(it.key)
            d["rot"].append(float(rot))
            d["geo_side"].append({"unsure": -1, "left": 0, "right": 1}[vote.cathode_side])
            d["geo_conf"].append(vote.confidence)
            d["axis_ok"].append(choose_axis(ink, box, BAND) == axis)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for sp in SPLITS:
        d = data[sp]
        np.savez_compressed(
            out / f"{sp}.npz",
            x=np.stack(d["x"]) if d["x"] else np.zeros((0, SIZE, SIZE, 3), np.uint8),
            y=np.array(d["y"], np.int8),
            cls=np.array(d["cls"]),
            drafter=np.array(d["drafter"]),
            key=np.array(d["key"]),
            rot=np.array(d["rot"], np.float32),
            geo_side=np.array(d["geo_side"], np.int8),
            geo_conf=np.array(d["geo_conf"], np.float32),
            axis_ok=np.array(d["axis_ok"], bool),
        )
        counts[sp] = {c: d["cls"].count(c) for c in CLASSES}
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "raw" / "cghd"))
    ap.add_argument("--out", default=str(ROOT / "data" / "polarity"))
    a = ap.parse_args()
    print(export(Path(a.src), Path(a.out)))
