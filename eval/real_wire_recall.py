"""B7 step 1c: wire recall and false ink on real ruled/grid photos, against hand-traced wire polylines.

Polylines (eval/datasets/dev_wires/*.json) are DRAFT, read by eye from a coordinate overlay (error
about 8 px). recall = share of polyline samples (every 3 px, outside component boxes) with ink within
TOL px. false = share of ink pixels (outside component boxes and text) farther than FAR px from every
polyline. Same ink as the pipeline: illumination correction + Sauvola, text boxes masked.

    uv run python -m eval.real_wire_recall
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps  # noqa: E402

import eval.real_dev as rd  # noqa: E402
from app.graph.perceiver import _mask_boxes, components_from_detections  # noqa: E402
from eval.wire_recall import f_dark_img  # noqa: E402

TOL, FAR = 10, 20


def load(key: str, items: dict, cmap: dict, rules: dict):
    item = items[key]
    rgb = rd.decode_image(Path(item.image).read_bytes())
    w0 = ImageOps.exif_transpose(Image.open(item.image)).size[0]
    scale = rgb.shape[1] / w0
    gray = rd.correct_illumination(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    ink = rd.binarize(gray)
    dets = [d for _, d in rd.gt_detections(item, cmap, rules, scale)]
    comps, texts = components_from_detections(dets)
    ink = _mask_boxes(ink, [t.bbox for t in texts])
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), ink, [c.bbox for c in comps]


def score(ink: np.ndarray, boxes: list, wires: list) -> tuple[float, float, int]:
    h, w = ink.shape
    gt = np.zeros((h, w), np.uint8)
    pts = []
    for poly in wires:
        for a, b in zip(poly, poly[1:], strict=False):
            cv2.line(gt, tuple(a), tuple(b), 1, 1)
            n = max(int(np.hypot(b[0] - a[0], b[1] - a[1]) // 3), 1)
            pts += [
                (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)
            ]
    inbox = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(inbox, (int(x1) - 4, int(y1) - 4), (int(x2) + 4, int(y2) + 4), 1, -1)
    near_ink = (
        cv2.dilate(
            ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOL + 1,) * 2)
        )
        > 0
    )
    ok = tot = 0
    for x, y in pts:
        xi, yi = min(int(round(x)), w - 1), min(int(round(y)), h - 1)
        if inbox[yi, xi]:
            continue
        tot += 1
        ok += bool(near_ink[yi, xi])
    far = cv2.dilate(gt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FAR + 1,) * 2)) == 0
    cand = ink & (inbox == 0)
    return ok / max(tot, 1), float((cand & far).sum() / max(cand.sum(), 1)), tot


def main() -> None:
    _, cmap = rd.load_class_map(rd.CLASS_MAP)
    rules = rd.load_contained_remaps(rd.CLASS_MAP)
    items = {it.key: it for it in rd.collect(rd.ROOT / "data" / "raw" / "cghd")[0]}
    rows = []
    for f in sorted((ROOT / "eval" / "datasets" / "dev_wires").glob("*.json")):
        spec = json.loads(f.read_text(encoding="utf-8"))
        gray, ink, boxes = load(spec["photo"], items, cmap, rules)
        for name, m in (("baseline", ink), ("dark_img", f_dark_img(ink, gray))):
            r, fa, n = score(m, boxes, spec["wires"])
            rows.append(
                {
                    "photo": spec["photo"],
                    "ink": name,
                    "recall": round(r, 3),
                    "false": round(fa, 3),
                    "samples": n,
                }
            )
            print(rows[-1])
    (ROOT / "docs" / "research" / "b7-real-wire-recall.json").write_text(
        json.dumps(rows, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
