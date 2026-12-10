"""B5: reference netlists for real hand-drawn photos (the dev set). Tools, not data.

CGHD photos have boxes (and rotation) but no connectivity. This module picks small DC circuits
from the dev drafters only (never the five test drafters in training/class_map.yaml, so D-DET
stays untouched), draws numbered boxes on them so a person can read off the nets, and checks the
annotation files. Photos stay in data/raw/ (not committed); an annotation file is
`eval/datasets/dev/<photo key>.json`:

    {"photo": "<key>", "drafter": "12", "annotator": "claude-draft", "status": "draft",
     "paper": "plain|ruled|grid", "components": {"R1": {"kind": "resistor", "box": 3}, ...},
     "nets": [["V1.pos", "R1.a"], ["R1.b", "D1.anode"], ...], "notes": ""}

Terminal ids follow `app.schemas.KIND_ROLES`: a resistor has a and b, a battery pos and neg, a
diode / LED anode and cathode, a ground gnd. A terminal that touches no wire is left out of
`nets` and listed in `"open": [...]`. Run `uv run python -m eval.datasets.devset --help`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps" / "api"))

from app.schemas import KIND_ROLES  # noqa: E402

from training.convert_cghd import (  # noqa: E402
    CLASS_MAP,
    collect,
    contained_overrides,
    load_class_map,
    load_contained_remaps,
)

DEV_DIR = ROOT / "eval" / "datasets" / "dev"
DC_KINDS = (
    "resistor", "dc_source", "battery", "led", "diode", "switch", "lamp",
    "capacitor", "capacitor_polarized", "ground",
)  # fmt: skip
IGNORED_NAMES = ("terminal", "explanatory", "probe")  # harmless annotation boxes
DEV_DRAFTERS = ("5", "12", "21", "22", "29", "9", "24")  # = val drafters; never the test five
ID_PREFIX = {
    "resistor": "R", "dc_source": "V", "battery": "V", "led": "D", "diode": "D",
    "switch": "S", "lamp": "L", "capacitor": "C", "capacitor_polarized": "C", "ground": "G",
}  # fmt: skip
ROLES = {k: v for k, v in KIND_ROLES.items()}
ROLES["switch"] = ("a", "b")
ROLES["capacitor_polarized"] = ROLES.get("capacitor_polarized", ROLES.get("capacitor", ("a", "b")))


def photo_components(item, cmap, rules) -> list[dict]:
    """Numbered components of one CGHD photo, ordered top-to-bottom then left-to-right."""
    ov = contained_overrides(item, rules)
    rows = []
    for i, b in enumerate(item.boxes):
        kind = ov.get(i) or cmap.get(b.name, "other")
        if kind in DC_KINDS:
            rows.append((kind, i, b))
    rows.sort(key=lambda r: (round((r[2].y1 + r[2].y2) / 2 / 120), (r[2].x1 + r[2].x2) / 2))
    count: Counter[str] = Counter()
    out = []
    for kind, i, b in rows:
        p = ID_PREFIX[kind]
        count[p] += 1
        out.append(
            {"id": f"{p}{count[p]}", "kind": kind, "box": i, "bbox": (b.x1, b.y1, b.x2, b.y2)}
        )
    return out


def candidates(min_c: int = 3, max_c: int = 8, drafters: tuple[str, ...] = DEV_DRAFTERS) -> list:
    _, cmap = load_class_map(CLASS_MAP)
    rules = load_contained_remaps(CLASS_MAP)
    items, _ = collect(ROOT / "data" / "raw" / "cghd")
    out = []
    for it in items:
        if (it.drafter or "") not in drafters:
            continue
        ov = contained_overrides(it, rules)
        kinds = [ov.get(i) or cmap.get(b.name, "other") for i, b in enumerate(it.boxes)]
        if any(
            k == "other" and b.name not in IGNORED_NAMES
            for k, b in zip(kinds, it.boxes, strict=True)
        ):
            continue
        n = sum(k in DC_KINDS for k in kinds)
        if min_c <= n <= max_c and n >= 1:
            out.append((it, photo_components(it, cmap, rules)))
    return out


def overlay(item, comps: list[dict], out: Path, max_side: int = 1800) -> None:
    """Photo with each component's box and id drawn on it, to read the nets off."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    with Image.open(item.image) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
    s = min(1.0, max_side / max(img.size))
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    for c in comps:
        x1, y1, x2, y2 = (v * s for v in c["bbox"])
        d.rectangle((x1, y1, x2, y2), outline=(220, 30, 30), width=3)
        d.text((x1, max(0, y1 - 26)), c["id"], fill=(220, 30, 30), font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=88)


def match_ids(ref: list[dict], other: list[dict]) -> tuple[dict[str, str], float] | None:
    """Map ids of the reference photo to ids of another photo of the same drawing.

    Boxes are compared by kind and by their centre relative to the extent of all components.
    Returns (ref id -> other id, worst margin) or None when the kinds differ or the assignment
    is not clearly the best (second-best cost under 1.5 times the best for some component).
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if sorted(c["kind"] for c in ref) != sorted(c["kind"] for c in other):
        return None

    def norm(cs: list[dict]) -> np.ndarray:
        pts = np.array(
            [[(c["bbox"][0] + c["bbox"][2]) / 2, (c["bbox"][1] + c["bbox"][3]) / 2] for c in cs]
        )
        lo, hi = pts.min(0), pts.max(0)
        return (pts - lo) / np.maximum(hi - lo, 1.0)

    a, b = norm(ref), norm(other)
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    cost[np.array([[r["kind"] != o["kind"] for o in other] for r in ref])] = 9.0
    rows, cols = linear_sum_assignment(cost)
    worst = 9.0
    for r, c in zip(rows, cols, strict=True):
        alt = np.sort(np.delete(cost[r], c))
        best = cost[r, c]
        if best > 0.25 or (len(alt) and alt[0] < 1.5 * best + 0.05):
            return None
        worst = min(worst, (alt[0] if len(alt) else 9.0) - best)
    return {ref[r]["id"]: other[c]["id"] for r, c in zip(rows, cols, strict=True)}, float(worst)


def build(write: bool = True) -> dict[str, list[str]]:
    """Expand drawings.yaml to one annotation file per photo. Returns {drawing: [dropped keys]}."""
    import re

    import yaml

    spec = yaml.safe_load((ROOT / "eval" / "datasets" / "dev_drawings.yaml").read_text("utf-8"))
    test = set(yaml.safe_load(CLASS_MAP.read_text("utf-8"))["split_drafters"]["test"])
    all_drafters = tuple(
        sorted({it.drafter or "" for it in collect(ROOT / "data" / "raw" / "cghd")[0]} - test)
    )
    by_drawing: dict[str, list] = {}
    for it, comps in candidates(1, 30, all_drafters):
        by_drawing.setdefault(re.sub(r"_P\d+$", "", it.key), []).append((it, comps))
    dropped: dict[str, list[str]] = {}
    DEV_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in spec["drawings"].items():
        photos = sorted(by_drawing.get(name, []), key=lambda x: x[0].key)
        if not photos:
            raise SystemExit(f"{name}: no photo found")
        ref_item, ref_comps = photos[0]
        for it, comps in photos:
            mapped = (
                match_ids(ref_comps, comps)
                if it is not ref_item
                else ({c["id"]: c["id"] for c in comps}, 9.0)
            )
            if mapped is None:
                dropped.setdefault(name, []).append(it.key)
                continue
            m, margin = mapped
            nets = [[m[t.split(".")[0]] + "." + t.split(".")[1] for t in net] for net in d["nets"]]
            rec = {
                "photo": it.key,
                "drawing": name,
                "drafter": it.drafter,
                "tier": d["tier"],
                "paper": d["paper"],
                "annotator": "claude-draft",
                "status": "draft",
                "components": {c["id"]: {"kind": c["kind"], "box": c["box"]} for c in comps},
                "nets": nets,
                "open": [],
                "id_match_margin": round(margin, 3),
                "note": d.get("note", ""),
                "review": d.get("review", ""),
            }
            if it is not ref_item and name != "":
                rec["mapped_from"] = ref_item.key
            if write:
                (DEV_DIR / f"{it.key}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return dropped


def validate(path: Path) -> list[str]:
    """Problems in one annotation file (empty list = fine)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    errs: list[str] = []
    comps = d["components"]
    terms = {f"{cid}.{r}" for cid, c in comps.items() for r in ROLES[c["kind"]]}
    seen: Counter[str] = Counter()
    for net in d["nets"]:
        if len(net) < 2:
            errs.append(f"net with fewer than 2 terminals: {net}")
        for t in net:
            seen[t] += 1
            if t not in terms:
                errs.append(f"unknown terminal {t}")
    for t, n in seen.items():
        if n > 1:
            errs.append(f"terminal {t} appears in {n} nets")
    open_t = set(d.get("open", []))
    for t in open_t:
        if t not in terms:
            errs.append(f"unknown open terminal {t}")
        if t in seen:
            errs.append(f"terminal {t} is both open and in a net")
    missing = terms - set(seen) - open_t
    if missing:
        errs.append(f"terminals neither in a net nor open: {sorted(missing)}")
    return errs


def pairs(path: Path) -> set[frozenset[str]]:
    """Terminal-pair graph label: every unordered pair of terminals that share a net."""
    d = json.loads(path.read_text(encoding="utf-8"))
    out: set[frozenset[str]] = set()
    for net in d["nets"]:
        for i, a in enumerate(net):
            for b in net[i + 1 :]:
                out.add(frozenset((a, b)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("candidates")
    ov = sub.add_parser("overlay", help="write numbered-box overlays of every candidate")
    ov.add_argument("--out", required=True)
    sub.add_parser("validate")
    sub.add_parser("build", help="expand dev_drawings.yaml into eval/datasets/dev/<photo>.json")
    a = ap.parse_args()
    if a.cmd == "candidates":
        c = candidates()
        print(len(c), "candidate photos in dev drafters")
        print(Counter(it.drafter for it, _ in c))
    elif a.cmd == "overlay":
        for it, comps in candidates():
            overlay(it, comps, Path(a.out) / f"{it.key}.jpg")
            print(it.key, it.drafter, [f"{c['id']}:{c['kind']}" for c in comps])
    elif a.cmd == "build":
        dropped = build()
        print(len(list(DEV_DIR.glob("*.json"))), "annotation files written")
        for k, v in dropped.items():
            print("  ids not matched, photo left out:", k, v)
    else:
        bad = 0
        for p in sorted(DEV_DIR.glob("*.json")):
            e = validate(p)
            bad += bool(e)
            print(p.name, e or "OK")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
