"""Train the YOLO26n circuit-symbol detector (docs/05 §2.2, ADR-0002, ADR-0010).

Runs on a CPU (slow, overnight) or a CUDA GPU such as a free Colab T4:

    uv run --group train python training/train.py --cfg training/data.yaml --device cpu
    python training/train.py --cfg /content/cghd_yolo/data.yaml --device cuda \
        --project /content/drive/MyDrive/circuitsight-training/runs        # Colab

A dropped session continues from the last checkpoint with `--resume`.

Ultralytics is AGPL-3.0, so it only lives in the `train` dependency group and is imported
lazily here. The API never imports it: inference uses the exported ONNX through onnxruntime.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL = "yolo26n.pt"
GATE_MAP50 = 0.60  # Gate G1 (docs/12): mAP@0.5 on v1 classes excluding `other`
GATE_RECALL = 0.75  # ... and LED / diode recall
GATE_RECALL_CLASSES = ("led", "diode")
REPORT_CLASSES = ("led", "diode", "battery", "junction", "crossover")


def global_seed() -> int:
    data = yaml.safe_load((ROOT / "config" / "seeds.yaml").read_text(encoding="utf-8"))
    return int(data["global"])


def resolve_data_yaml(
    cfg: Path, data_root: Path | None = None, out_dir: Path | None = None
) -> Path:
    """Return a data.yaml whose `path` is absolute.

    The converter writes `path: .` inside the dataset folder so the zip can be unpacked anywhere.
    Ultralytics resolves a relative `path` against its own datasets dir, not the yaml, so a
    relative path is rewritten into `<out_dir>/data.resolved.yaml`. Put out_dir next to the run
    (on Drive in Colab): the checkpoint remembers this file, and `--resume` needs it again.
    """
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    root = Path(data.get("path") or ".")
    if data_root is not None:
        root = data_root
    elif not root.is_absolute():
        root = (cfg.parent / root).resolve()
    if Path(data.get("path") or ".") == root:
        return cfg
    data["path"] = root.as_posix()
    folder = out_dir or Path(tempfile.mkdtemp(prefix="cs_data_"))
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "data.resolved.yaml"
    tmp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return tmp


def albumentations_list() -> list[Any]:
    """Extra photometric + 90° augmentations (docs/05 §2.2). Boxes follow spatial transforms."""
    import albumentations as A

    return [
        A.RandomRotate90(p=0.5),
        A.OneOf([A.Blur(blur_limit=5), A.MotionBlur(blur_limit=5), A.GaussianBlur()], p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        A.ImageCompression(quality_range=(40, 95), p=0.3),
        A.ToGray(p=0.1),
    ]


def build_train_args(
    data: Path,
    *,
    device: str,
    epochs: int = 80,
    patience: int = 20,
    imgsz: int = 640,
    batch: int = 16,
    workers: int = 2,
    project: Path | None = None,
    name: str = "yolo26n_circuits",
    seed: int | None = None,
    save_period: int = 5,
    cls_pw: float = 0.0,
) -> dict[str, Any]:
    """Keyword arguments for `YOLO.train` (pure, unit-tested). Augmentations are added later."""
    if device not in ("cpu", "cuda") and not device.isdigit():
        raise ValueError(f"--device must be cpu, cuda or a GPU index, got {device!r}")
    if not 1 <= epochs <= 300:
        raise ValueError("epochs out of range")
    if not 0.0 <= cls_pw <= 1.0:
        raise ValueError("cls_pw must be between 0 and 1")
    args: dict[str, Any] = {
        "data": str(data),
        "device": "0" if device == "cuda" else device,
        "epochs": epochs,
        "patience": patience,  # early stopping on val fitness
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "project": str(project or ROOT / "training" / "runs"),
        "name": name,
        "exist_ok": True,  # the same folder on Drive is reused across sessions
        "seed": global_seed() if seed is None else seed,
        "deterministic": True,
        "save_period": save_period,  # periodic checkpoints survive a dropped Colab session
        # geometry: ±10° rotation and mild perspective (sketches are photographed at an angle)
        "degrees": 10.0,
        "perspective": 0.0005,
        "translate": 0.1,
        "scale": 0.3,
        # schematic symbols are not mirror-invariant (diode/battery polarity): no flips
        "fliplr": 0.0,
        "flipud": 0.0,
        # pencil/pen on paper: little hue, some saturation/value change
        "hsv_h": 0.0,
        "hsv_s": 0.3,
        "hsv_v": 0.4,
        "mosaic": 1.0,
        "close_mosaic": 10,
        "plots": True,
    }
    if cls_pw > 0:  # ADR-0014: partial inverse-frequency class weighting (Ultralytics cls_pw)
        args["cls_pw"] = cls_pw
    return args


def gate_report(
    names: dict[int, str] | Sequence[str],
    ap50: dict[str, float],
    ap: dict[str, float],
    recall: dict[str, float],
) -> dict[str, Any]:
    """Gate G1 numbers from per-class metrics (pure, unit-tested)."""
    labels = list(names.values()) if isinstance(names, dict) else list(names)
    scored = [c for c in labels if c != "other" and c in ap50]
    map50 = sum(ap50[c] for c in scored) / len(scored) if scored else 0.0
    rec = {c: recall.get(c) for c in GATE_RECALL_CLASSES}
    recall_ok = all(v is not None and v >= GATE_RECALL for v in rec.values())
    return {
        "map50_excl_other": round(map50, 4),
        "recall": {c: None if v is None else round(v, 4) for c, v in rec.items()},
        "per_class": {
            c: {
                "ap50": round(ap50[c], 4),
                "ap50_95": round(ap.get(c, 0.0), 4),
                "recall": round(recall.get(c, 0.0), 4),
            }
            for c in labels
            if c in ap50
        },
        "missing_report_classes": [c for c in REPORT_CLASSES if c not in ap50],
        "gate_g1": bool(map50 >= GATE_MAP50 and recall_ok),
    }


def metrics_summary(metrics: Any) -> dict[str, Any]:
    """Flatten an Ultralytics DetMetrics into overall + per-class numbers and the G1 verdict."""
    box = metrics.box
    names = metrics.names
    idx = [int(i) for i in box.ap_class_index]
    ap50 = {names[i]: float(box.ap50[k]) for k, i in enumerate(idx)}
    ap = {names[i]: float(box.ap[k]) for k, i in enumerate(idx)}
    rec = {names[i]: float(box.r[k]) for k, i in enumerate(idx)}
    return {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        **gate_report(names, ap50, ap, rec),
    }


def print_summary(summary: dict[str, Any]) -> None:
    print(f"mAP@0.5       {summary['map50']:.4f}")
    print(f"mAP@0.5:0.95  {summary['map50_95']:.4f}")
    print(f"mAP@0.5 excl. other (G1 >= {GATE_MAP50}): {summary['map50_excl_other']:.4f}")
    print(f"{'class':<22}{'AP50':>8}{'AP50-95':>9}{'recall':>8}")
    for c, m in summary["per_class"].items():
        mark = " *" if c in REPORT_CLASSES else ""
        print(f"{c:<22}{m['ap50']:>8.4f}{m['ap50_95']:>9.4f}{m['recall']:>8.4f}{mark}")
    if summary["missing_report_classes"]:
        print(f"no val instances for: {', '.join(summary['missing_report_classes'])}")
    print(f"LED/diode recall (G1 >= {GATE_RECALL}): {summary['recall']}")
    print(f"Gate G1: {'PASS' if summary['gate_g1'] else 'FAIL'}")


def last_checkpoint(project: Path, name: str) -> Path:
    return project / name / "weights" / "last.pt"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cfg", type=Path, default=ROOT / "training" / "data.yaml")
    ap.add_argument("--device", default="cpu", help="cpu | cuda | GPU index")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", type=Path, default=ROOT / "training" / "runs")
    ap.add_argument("--name", default="yolo26n_circuits")
    ap.add_argument("--data-root", type=Path, default=None, help="override `path` in data.yaml")
    ap.add_argument("--model", default=MODEL, help="pretrained weights to start from")
    ap.add_argument("--resume", action="store_true", help="continue from <project>/<name>/last.pt")
    ap.add_argument("--summary-json", type=Path, default=None, help="write val metrics here")
    ap.add_argument(
        "--cls-pw", type=float, default=0.0, help="class-weight power, 0 = off (ADR-0014)"
    )
    args = ap.parse_args(argv)

    from ultralytics import YOLO  # AGPL: train group only, never at API import time

    if args.resume:
        ckpt = last_checkpoint(args.project, args.name)
        if not ckpt.exists():
            print(f"no checkpoint at {ckpt}; start without --resume", file=sys.stderr)
            return 2
        print(f"resuming from {ckpt}")
        model = YOLO(str(ckpt))
        model.train(resume=True)
    else:
        if args.device == "cpu":
            print("training on CPU: expect many hours; a Colab T4 is the faster path (ADR-0010)")
        data = resolve_data_yaml(args.cfg, args.data_root, args.project / args.name)
        train_args = build_train_args(
            data,
            device=args.device,
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            project=args.project,
            name=args.name,
            cls_pw=args.cls_pw,
        )
        train_args["augmentations"] = albumentations_list()
        model = YOLO(args.model)
        model.train(**train_args)

    best = args.project / args.name / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(split="val", device="0" if args.device == "cuda" else args.device)
    summary = metrics_summary(metrics)
    print_summary(summary)
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"best weights: {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
