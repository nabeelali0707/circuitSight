"""Check the exported detector locally on CPU before using it (ADR-0010, docs/05 §2.2).

    uv run python training/verify_onnx.py --onnx models/yolo26n_circuits.onnx \
        --images data/cghd_yolo/images/val --reference onnx_predictions.json

1. Loads the file through app.perception.detect.Detector (onnxruntime, CPUExecutionProvider).
2. Reports the output layout: classic (1, 4 + nc, anchors) or end-to-end (1, N, 6).
3. Checks the class order in the ONNX metadata against training/class_map.yaml (Detector maps
   class indices with the class map, so a different order would mislabel every box).
4. Runs the same validation images as the Colab export cell and compares boxes with the
   reference predictions Ultralytics made there: same class, IoU >= --iou, |conf diff| <= --dconf.

Exit code 0 only if every check passes. Needs no Ultralytics (runtime dependencies only).
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))

Box = dict[str, Any]  # {"cls": str, "conf": float, "xyxy": [x1, y1, x2, y2]}


def output_layout(shape: Sequence[Any], n_classes: int) -> str:
    """Name the head layout from the ONNX output shape."""
    dims = list(shape)
    if len(dims) == 3 and dims[-1] == 6:
        return "end2end"
    if len(dims) == 3 and dims[1] == 4 + n_classes:
        return "classic"
    return f"unknown {dims}"


def metadata_names(custom: dict[str, str]) -> list[str] | None:
    raw = custom.get("names")
    if not raw:
        return None
    names = ast.literal_eval(raw)
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare(
    ours: Sequence[Box],
    ref: Sequence[Box],
    *,
    min_conf: float,
    iou_min: float = 0.9,
    dconf: float = 0.05,
) -> dict[str, Any]:
    """Greedy one-to-one matching of confident boxes (pure, unit-tested).

    Boxes near the confidence cut-off are left out on both sides: a 0.01 score difference must
    not count as a missing box. A box counts as matched when class agrees, IoU >= iou_min and the
    scores differ by at most dconf.
    """
    margin = dconf
    r = [b for b in ref if b["conf"] >= min_conf + margin]
    o = [b for b in ours if b["conf"] >= min_conf + margin]
    used: set[int] = set()
    matched = 0
    worst_iou, worst_dconf = 1.0, 0.0
    for rb in sorted(r, key=lambda b: -b["conf"]):
        best, best_iou = None, 0.0
        for k, ob in enumerate(o):
            if k in used or ob["cls"] != rb["cls"]:
                continue
            v = iou(rb["xyxy"], ob["xyxy"])
            if v > best_iou:
                best, best_iou = k, v
        if best is None:
            continue
        d = abs(o[best]["conf"] - rb["conf"])
        if best_iou >= iou_min and d <= dconf:
            used.add(best)
            matched += 1
            worst_iou, worst_dconf = min(worst_iou, best_iou), max(worst_dconf, d)
    return {
        "ref": len(r),
        "ours": len(o),
        "matched": matched,
        "missing": len(r) - matched,
        "extra": len(o) - matched,
        "worst_iou": round(worst_iou, 4),
        "worst_dconf": round(worst_dconf, 4),
    }


def run(
    onnx: Path, images: Path, reference: Path, iou_min: float, dconf: float, min_rate: float
) -> int:
    import cv2
    import yaml
    from app.config import thresholds
    from app.perception.detect import Detector

    det = Detector.load(str(onnx))
    if det is None:
        print(f"cannot load {onnx} (missing file or training/class_map.yaml)")
        return 2
    ok = True
    out = det.session.get_outputs()[0]
    layout = output_layout(out.shape, len(det.classes))
    print(f"weights sha256[:12] {det.weights_hash} | input {det.imgsz}px | output {out.shape}")
    print(f"output layout: {layout}")
    ok &= layout in ("classic", "end2end")

    cmap = yaml.safe_load((ROOT / "training" / "class_map.yaml").read_text(encoding="utf-8"))
    names = metadata_names(det.session.get_modelmeta().custom_metadata_map)
    if names is None:
        print("no class names in ONNX metadata: cannot check the class order")
        ok = False
    elif names != list(cmap["v1_classes"]):
        print("class order differs from class_map.yaml:")
        print(f"  onnx: {names}\n  map:  {cmap['v1_classes']}")
        ok = False
    else:
        print(f"class order matches class_map.yaml ({len(names)} classes)")

    rec = json.loads(reference.read_text(encoding="utf-8"))
    if rec.get("onnx_sha256") and rec["onnx_sha256"][:12] != det.weights_hash:
        print("warning: reference predictions were made with a different ONNX file")
    min_conf = max(float(thresholds()["detect"]["default_conf"]), float(rec["conf"]))
    totals = {"ref": 0, "ours": 0, "matched": 0}
    for name, ref_boxes in sorted(rec["images"].items()):
        path = images / name
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"{name}: image not found in {images}")
            ok = False
            continue
        ours = [
            {"cls": d.cls, "conf": d.conf, "xyxy": list(d.bbox)}
            for d in det.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ]
        c = compare(ours, ref_boxes, min_conf=min_conf, iou_min=iou_min, dconf=dconf)
        for k in totals:
            totals[k] += c[k]
        print(f"{name}: {c}")
    recall = totals["matched"] / totals["ref"] if totals["ref"] else 1.0
    precision = totals["matched"] / totals["ours"] if totals["ours"] else 1.0
    print(
        f"matched {totals['matched']}/{totals['ref']} reference boxes "
        f"(recall {recall:.3f}, precision {precision:.3f}; need >= {min_rate})"
    )
    ok &= totals["ref"] > 0 and recall >= min_rate and precision >= min_rate
    print("VERIFY ONNX:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--onnx", type=Path, default=ROOT / "models" / "yolo26n_circuits.onnx")
    ap.add_argument("--images", type=Path, default=ROOT / "data" / "cghd_yolo" / "images" / "val")
    ap.add_argument("--reference", type=Path, required=True, help="onnx_predictions.json")
    ap.add_argument("--iou", type=float, default=0.9)
    ap.add_argument("--dconf", type=float, default=0.05)
    ap.add_argument("--min-rate", type=float, default=0.95)
    args = ap.parse_args(argv)
    return run(args.onnx, args.images, args.reference, args.iou, args.dconf, args.min_rate)


if __name__ == "__main__":
    raise SystemExit(main())
