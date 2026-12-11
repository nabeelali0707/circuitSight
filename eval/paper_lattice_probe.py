"""B7 step 1: does the paper-lattice detector tell plain, ruled and grid paper apart?

Runs on the 40 dev photos, whose paper type I labelled by eye in B5a. Prints the two strengths per
photo and the separation between types. `--scan` scores other CGHD photos (never the 5 test
drafters) to pick unseen ruled/grid photos for a later check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))
sys.path.insert(0, str(ROOT))

from app.perception import lattice  # noqa: E402
from app.perception.preprocess import decode_image  # noqa: E402

TEST_DRAFTERS = {"3", "11", "13", "15", "20"}


def gray_of(path: Path) -> np.ndarray:
    rgb = decode_image(path.read_bytes())
    return np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)


def is_v1_simple(it: object, cmap: dict[str, str]) -> bool:
    """Only v1 parts (no AC, transistors, ICs...), 3 to 8 real parts, and at least one source."""
    ignore = {"terminal", "explanatory", "probe"}
    kinds = []
    for b in it.boxes:  # type: ignore[attr-defined]
        if b.name in ignore:
            continue
        if b.name not in cmap:
            return False
        kinds.append(cmap[b.name])
    parts = [k for k in kinds if k not in ("text", "junction", "crossover")]
    return 3 <= len(parts) <= 8 and any(k in ("battery", "dc_source") for k in parts)


def scan(items: dict, n: int, simple: bool = False) -> None:
    """Score random photos that are not dev photos and not from a test drafter."""
    import random

    from eval import real_dev as rd

    dev = {p.stem for p in (ROOT / "eval" / "datasets" / "dev").glob("*.json")}
    _, cmap = rd.load_class_map(rd.CLASS_MAP)
    pool = sorted(
        k
        for k, it in items.items()
        if it.drafter not in TEST_DRAFTERS
        and k not in dev
        and (not simple or is_v1_simple(it, cmap))
    )
    print("pool", len(pool), flush=True)
    random.Random(0).shuffle(pool)
    OUT = (
        ROOT
        / "docs"
        / "research"
        / ("b7-lattice-simple.json" if simple else "b7-lattice-scan.json")
    )
    out = []
    for key in pool[:n]:
        lat = lattice.estimate(gray_of(items[key].image))
        out.append(
            {
                "photo": key,
                "drafter": items[key].drafter,
                "rows": round(lat.rows_strength, 1),
                "cols": round(lat.cols_strength, 1),
                "kind": lat.kind,
                "spacing": [round(float(x.spacing), 1) for x in lat.families],
            }
        )
        if len(out) % 25 == 0:
            print(len(out), flush=True)
            OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    from collections import Counter

    print(Counter(x["kind"] for x in out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "research" / "b7-lattice-dev.json"))
    ap.add_argument("--scan", type=int, default=0, help="score N random other CGHD photos")
    ap.add_argument("--simple", action="store_true", help="with --scan: only v1-scope drawings")
    args = ap.parse_args()
    from eval import real_dev as rd

    items = {it.key: it for it in rd.collect(rd.ROOT / "data" / "raw" / "cghd")[0]}
    if args.scan:
        scan(items, args.scan, args.simple)
        return
    rows = []
    for f in sorted((ROOT / "eval" / "datasets" / "dev").glob("*.json")):
        ann = json.loads(f.read_text(encoding="utf-8"))
        lat = lattice.estimate(gray_of(items[ann["photo"]].image))
        rows.append(
            {
                "photo": ann["photo"],
                "paper": ann["paper"],
                "rows": round(lat.rows_strength, 3),
                "cols": round(lat.cols_strength, 3),
                "kind": lat.kind,
                "spacing": [round(x.spacing, 1) for x in lat.families],
            }
        )
        print(rows[-1])
    Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for p in ("plain", "ruled", "grid"):
        r = [x for x in rows if x["paper"] == p]
        rs = sorted(x["rows"] for x in r)
        cs = sorted(x["cols"] for x in r)
        print(
            p,
            len(r),
            "rows min/med/max",
            rs[0],
            rs[len(rs) // 2],
            rs[-1],
            "| cols",
            cs[0],
            cs[len(cs) // 2],
            cs[-1],
        )


if __name__ == "__main__":
    main()
