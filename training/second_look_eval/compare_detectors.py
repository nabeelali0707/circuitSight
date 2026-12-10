"""B1e: compare two detectors (and the wired second look) on the same CGHD val photos.

    uv run python -m training.second_look_eval.compare_detectors OLD.onnx NEW.onnx out.json

Runs each model with the decoder the app uses (per-class thresholds, LED/diode merge), then with
the second look (proposals down to `second_look.proposal_floor`). Scores per drafter group:
`old_val` (d5 d12 d21 d22 d29: never trained on by either model) and `new_only` (d9 d24: the old
model trained on them, so that group is NOT a fair comparison and is reported for the new model).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, "apps/api")
from app.config import thresholds  # noqa: E402
from app.perception.detect import Detector  # noqa: E402
from app.perception.second_look import SecondLook  # noqa: E402

ROOT = Path("data/cghd_yolo_v4")
OLD_VAL = {"d5", "d12", "d21", "d22", "d29"}
FAM = ("led", "diode")


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gts_of(img: Path, classes: list[str], W: int, H: int):
    out = []
    for ln in (ROOT / "labels" / "val" / (img.stem + ".txt")).read_text().splitlines():
        if ln.strip():
            c, cx, cy, w, h = ln.split()
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            out.append((classes[int(c)], (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    return out


def run(model: str, sl: SecondLook | None) -> dict:
    det = Detector.load(model)
    assert det is not None
    floor = float(thresholds()["second_look"]["proposal_floor"])
    rows = []
    for n, img in enumerate(sorted((ROOT / "images" / "val").iterdir())):
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(img)).convert("RGB"))
        H, W = rgb.shape[:2]
        gts = [g for g in gts_of(img, det.classes, W, H) if g[0] in FAM]
        std = [d for d in det.detect(rgb) if d.cls in FAM]
        rec = {
            "img": img.name,
            "group": "old_val" if img.name.split("_")[0] in OLD_VAL else "new_only",
            "gts": [[c, list(b)] for c, b in gts],
            "std": [[d.cls, d.conf, list(d.bbox)] for d in std],
            "sl": None,
        }
        if sl is not None:
            props = [d for d in det.detect_proposals(rgb, floor) if d.cls in FAM]
            looks = sl.look(rgb, [d.bbox for d in props], [d.conf for d in props])
            rec["sl"] = [
                [d.cls, d.conf, list(d.bbox), k.call] for d, k in zip(props, looks, strict=True)
            ]
        rows.append(rec)
        if n % 100 == 0:
            print(model, n, flush=True)
    return {"hash": det.weights_hash, "rows": rows}


def score(rows: list[dict]) -> dict:
    n = len(rows)
    n_led = n_dio = led_found = led_as_dio = dio_found = 0
    n_pred_led = tp_led = 0
    sl = {
        "led_right_or_asked": 0,
        "accepted_led": 0,
        "asked": 0,
        "false_led_accepted": 0,
        "questions": 0,
    }
    for r in rows:
        for c, b in r["gts"]:
            hit = [p for p in r["std"] if iou(p[2], b) >= 0.5]
            if c == "led":
                n_led += 1
                led_found += any(p[0] == "led" for p in hit)
                led_as_dio += (not any(p[0] == "led" for p in hit)) and any(
                    p[0] == "diode" for p in hit
                )
            else:
                n_dio += 1
                dio_found += any(p[0] == "diode" for p in hit)
        for p in r["std"]:
            if p[0] == "led":
                n_pred_led += 1
                tp_led += any(c == "led" and iou(p[2], b) >= 0.5 for c, b in r["gts"])
        if r["sl"] is None:
            continue
        for c, b in r["gts"]:
            if c != "led":
                continue
            hit = [p for p in r["sl"] if iou(p[2], b) >= 0.5 and p[3] != "drop"]
            sl["led_right_or_asked"] += any(p[3] in ("led", "ask") for p in hit)
        for p in r["sl"]:
            match = [c for c, b in r["gts"] if iou(p[2], b) >= 0.5]
            if p[3] == "led":
                sl["accepted_led"] += 1
                sl["false_led_accepted"] += "led" not in match
            if p[3] == "ask":
                sl["asked"] += 1
    sl["questions_per_photo"] = round(sl["asked"] / max(n, 1), 3)
    return {
        "photos": n,
        "gt_led": n_led,
        "gt_diode": n_dio,
        "led_recall": round(led_found / max(n_led, 1), 3),
        "led_as_diode": led_as_dio,
        "led_precision": round(tp_led / max(n_pred_led, 1), 3),
        "false_leds": n_pred_led - tp_led,
        "diode_recall": round(dio_found / max(n_dio, 1), 3),
        "second_look": {
            **sl,
            "led_right_or_asked_rate": round(sl["led_right_or_asked"] / max(n_led, 1), 3),
        },
    }


def main() -> None:
    old, new, out = sys.argv[1:4]
    sl = SecondLook.load()
    result = {}
    for name, model in (("old", old), ("new", new)):
        data = run(model, sl)
        result[name] = {
            "hash": data["hash"],
            "old_val": score([r for r in data["rows"] if r["group"] == "old_val"]),
            "new_only": score([r for r in data["rows"] if r["group"] == "new_only"]),
            "all": score(data["rows"]),
        }
        print(name, json.dumps(result[name], indent=1), flush=True)
    Path(out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
