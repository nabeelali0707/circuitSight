"""YOLO26n ONNX inference on CPU (docs/05 §2, ADR-0002).

Output decoding handles the two layouts Ultralytics exports produce:
- end-to-end / NMS-free: (1, N, 6) rows of [x1, y1, x2, y2, score, class]
- classic: (1, 4 + n_classes, anchors) with cx, cy, w, h -> NMS here
training/export_onnx.py uses Ultralytics' default export (`nms` unset), which per the Ultralytics
docs gives the classic layout; `nms=False` on YOLO26 would give the NMS-free (1, 300, 6) head.
training/verify_onnx.py prints the layout of the real file and compares our decoding with the
Ultralytics predictions made in Colab; record its result in the devlog (ADR-0010).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from app.config import REPO_ROOT, thresholds


@dataclass(frozen=True)
class Detection:
    cls: str
    conf: float
    bbox: tuple[float, float, float, float]


def _letterbox(
    rgb: npt.NDArray[np.uint8], size: int
) -> tuple[npt.NDArray[np.float32], float, tuple[float, float]]:
    h, w = rgb.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    blob = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return blob, r, (left, top)


def _nms(boxes: npt.NDArray[np.float64], scores: npt.NDArray[np.float64], iou: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ov = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ov < iou]
    return keep


def decode(
    out: npt.NDArray[np.float64], classes: list[str], conf: float, iou: float
) -> list[tuple[int, float, npt.NDArray[np.float64]]]:
    """Return (class index, score, xyxy in letterbox pixels)."""
    arr = np.asarray(out, dtype=np.float64)[0]
    if arr.ndim == 2 and arr.shape[1] == 6:  # end-to-end
        return [(int(r[5]), float(r[4]), r[:4]) for r in arr if r[4] >= conf]
    preds = arr.T  # (anchors, 4 + nc)
    scores_all = preds[:, 4:]
    cls_idx = scores_all.argmax(axis=1)
    scores = scores_all.max(axis=1)
    mask = scores >= conf
    if not mask.any():
        return []
    cxcywh = preds[mask, :4]
    boxes = np.stack(
        [
            cxcywh[:, 0] - cxcywh[:, 2] / 2,
            cxcywh[:, 1] - cxcywh[:, 3] / 2,
            cxcywh[:, 0] + cxcywh[:, 2] / 2,
            cxcywh[:, 1] + cxcywh[:, 3] / 2,
        ],
        axis=1,
    )
    sc, ci = scores[mask], cls_idx[mask]
    out_list = []
    for c in np.unique(ci):
        idx = np.where(ci == c)[0]
        for k in _nms(boxes[idx], sc[idx], iou):
            out_list.append((int(c), float(sc[idx][k]), boxes[idx][k]))
    return out_list


class Detector:
    def __init__(self, session: Any, classes: list[str], imgsz: int, weights_hash: str) -> None:
        self.session = session
        self.classes = classes
        self.imgsz = imgsz
        self.weights_hash = weights_hash

    @classmethod
    def load(cls, path: str | None = None) -> Detector | None:
        default = str(REPO_ROOT / "models" / "yolo26n_circuits.onnx")
        p = Path(path or os.environ.get("DETECTOR_ONNX") or default)
        cmap = REPO_ROOT / "training" / "class_map.yaml"
        if not p.exists() or not cmap.exists():
            return None
        import onnxruntime as ort

        classes = list(yaml.safe_load(cmap.read_text(encoding="utf-8"))["v1_classes"])
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        imgsz = (
            int(sess.get_inputs()[0].shape[-1])
            if isinstance(sess.get_inputs()[0].shape[-1], int)
            else 640
        )
        return cls(sess, classes, imgsz, hashlib.sha256(p.read_bytes()).hexdigest()[:12])

    def detect(self, rgb: npt.NDArray[np.uint8]) -> list[Detection]:
        th = thresholds()["detect"]
        blob, r, (left, top) = _letterbox(rgb, self.imgsz)
        out = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0]
        dets = []
        for ci, score, box in decode(
            out, self.classes, float(th["default_conf"]), float(th["nms_iou"])
        ):
            name = self.classes[ci] if ci < len(self.classes) else "other"
            if score < float(th["per_class_conf"].get(name, th["default_conf"])):
                continue
            x1, y1, x2, y2 = ((box - np.array([left, top, left, top])) / r).tolist()
            dets.append(Detection(name, score, (x1, y1, x2, y2)))
        return dets
