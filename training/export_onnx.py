"""Export trained YOLO26n weights to ONNX for CPU inference (docs/05 §2.2, ADR-0002).

    python training/export_onnx.py --weights <run>/weights/best.pt \
        --images <dataset>/images/val --predictions-out <run>/onnx_predictions.json

Uses the default export head (`nms` unset): the classic layout (1, 4 + n_classes, anchors), which
app.perception.detect decodes with its own NMS. The file is copied to the expected repo path
models/yolo26n_circuits.onnx only when you run this locally; that file is git-ignored and must
never be committed. The printed SHA-256 is what verify_onnx.py and the eval report record.

With --images, the exported ONNX is also run through Ultralytics on a few validation images and
the boxes are saved as JSON: verify_onnx.py later compares our own CPU decoder against them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "models" / "yolo26n_circuits.onnx"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PRED_CONF = 0.25
PRED_IOU = 0.5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_images(folder: Path, n: int) -> list[Path]:
    """The first n images by name: deterministic, so Colab and local runs pick the same files."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)[:n]


def predictions_record(results: Sequence[Any], names: dict[int, str]) -> dict[str, Any]:
    """Ultralytics Results -> {image name: [{cls, conf, xyxy}]} in original image pixels."""
    out: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        boxes = r.boxes
        rows = []
        for xyxy, conf, cls in zip(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
        ):
            rows.append(
                {
                    "cls": names[int(cls)],
                    "conf": round(float(conf), 5),
                    "xyxy": [round(float(v), 2) for v in xyxy],
                }
            )
        out[Path(r.path).name] = rows
    return {"conf": PRED_CONF, "iou": PRED_IOU, "images": out}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True, help="best.pt from train.py")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--images", type=Path, default=None, help="val images for reference preds")
    ap.add_argument("--n-images", type=int, default=20)
    ap.add_argument("--predictions-out", type=Path, default=None)
    ap.add_argument(
        "--copy-to-models",
        action="store_true",
        help=f"also copy the ONNX to {TARGET.relative_to(ROOT)} (local machine only)",
    )
    args = ap.parse_args(argv)

    from ultralytics import YOLO  # AGPL: train group only

    model = YOLO(str(args.weights))
    onnx_path = Path(model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True))
    digest = sha256_file(onnx_path)
    print(f"onnx:    {onnx_path}")
    print(f"size:    {onnx_path.stat().st_size / 1e6:.2f} MB")
    print(f"sha256:  {digest}")
    print(f"expected local path (git-ignored, never commit): {TARGET.relative_to(ROOT)}")

    if args.copy_to_models:
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_path, TARGET)
        print(f"copied to {TARGET}")

    if args.images:
        imgs = sample_images(args.images, args.n_images)
        onnx_model = YOLO(str(onnx_path), task="detect")
        results = onnx_model.predict(
            [str(p) for p in imgs],
            imgsz=args.imgsz,
            conf=PRED_CONF,
            iou=PRED_IOU,
            device="cpu",
            verbose=False,
        )
        record = predictions_record(results, model.names)
        record["onnx_sha256"] = digest
        out = args.predictions_out or onnx_path.with_name("onnx_predictions.json")
        out.write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(f"reference predictions for {len(imgs)} images: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
