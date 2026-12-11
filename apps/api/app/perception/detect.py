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
    # runner-up reading of the same symbol: (class, score). Set when the second-best class of
    # the box, or an overlapping box of a look-alike class merged into this one, scored > 0.
    # The perceiver turns close LED/diode calls into a question instead of picking silently.
    alt: tuple[str, float] | None = None


# class index, score, xyxy, runner-up class index, runner-up score
Raw = tuple[int, float, "npt.NDArray[np.float64]", int, float]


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


def decode(out: npt.NDArray[np.float64], classes: list[str], conf: float, iou: float) -> list[Raw]:
    """Return (class index, score, xyxy in letterbox pixels, runner-up class, its score).

    `conf` is the lowest score any class may be kept at; per-class thresholds are applied by the
    caller. The end-to-end layout carries one class per row, so its runner-up is (-1, 0.0).
    """
    arr = np.asarray(out, dtype=np.float64)[0]
    if arr.ndim == 2 and arr.shape[1] == 6:  # end-to-end
        return [(int(r[5]), float(r[4]), r[:4], -1, 0.0) for r in arr if r[4] >= conf]
    preds = arr.T  # (anchors, 4 + nc)
    scores_all = preds[:, 4:]
    order = np.argsort(-scores_all, axis=1)
    cls_idx = order[:, 0]
    scores = np.take_along_axis(scores_all, order[:, :1], axis=1)[:, 0]
    alt_idx = order[:, 1] if scores_all.shape[1] > 1 else np.full(len(preds), -1)
    alt_sc = (
        np.take_along_axis(scores_all, order[:, 1:2], axis=1)[:, 0]
        if scores_all.shape[1] > 1
        else np.zeros(len(preds))
    )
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
    sc, ci, ai, asc = scores[mask], cls_idx[mask], alt_idx[mask], alt_sc[mask]
    out_list: list[Raw] = []
    for c in np.unique(ci):
        idx = np.where(ci == c)[0]
        for k in _nms(boxes[idx], sc[idx], iou):
            j = idx[k]
            out_list.append((int(c), float(sc[j]), boxes[j], int(ai[j]), float(asc[j])))
    return out_list


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_families(dets: list[Detection], families: list[list[str]], iou: float) -> list[Detection]:
    """One box per symbol across look-alike classes (e.g. LED vs diode).

    Per-class NMS can keep an LED box and a diode box on the same symbol, which would become two
    components. Keep the higher-scoring box and record the other class as its runner-up.
    """
    fam_of = {c: i for i, fam in enumerate(families) for c in fam}
    out: list[Detection] = [d for d in dets if d.cls not in fam_of]
    for fi in range(len(families)):
        group = sorted((d for d in dets if fam_of.get(d.cls) == fi), key=lambda d: -d.conf)
        kept: list[Detection] = []
        for d in group:
            hit = next((i for i, k in enumerate(kept) if _iou(k.bbox, d.bbox) >= iou), None)
            if hit is None:
                kept.append(d)
                continue
            k = kept[hit]
            if d.cls != k.cls and (k.alt is None or k.alt[0] != d.cls or k.alt[1] < d.conf):
                kept[hit] = Detection(k.cls, k.conf, k.bbox, (d.cls, d.conf))
        out.extend(kept)
    return out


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

    def detect_proposals(self, rgb: npt.NDArray[np.uint8], family_floor: float) -> list[Detection]:
        """Like `detect`, but LED/diode boxes are kept down to `family_floor` (second look)."""
        return self.detect(rgb, family_floor=family_floor)

    def detect(
        self, rgb: npt.NDArray[np.uint8], family_floor: float | None = None
    ) -> list[Detection]:
        th = thresholds()["detect"]
        fam = {c for f in th.get("class_families", []) for c in f} if family_floor else set()
        blob, r, (left, top) = _letterbox(rgb, self.imgsz)
        out = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0]
        default = float(th["default_conf"])
        per_class = {k: float(v) for k, v in (th.get("per_class_conf") or {}).items()}
        floor = min([default, *per_class.values(), *([family_floor] if family_floor else [])])
        dets = []
        for ci, score, box, ai, ascore in decode(out, self.classes, floor, float(th["nms_iou"])):
            name = self.classes[ci] if ci < len(self.classes) else "other"
            if score < (family_floor or 0.0 if name in fam else per_class.get(name, default)):
                continue
            x1, y1, x2, y2 = ((box - np.array([left, top, left, top])) / r).tolist()
            alt = (self.classes[ai], round(ascore, 4)) if 0 <= ai < len(self.classes) else None
            dets.append(Detection(name, score, (x1, y1, x2, y2), alt if ascore > 0 else None))
        # LED/diode families also get the second-look floor; dedupe-only families (e.g. plain vs
        # polarized capacitor) just keep one box per symbol
        families = [
            list(f) for f in [*th.get("class_families", []), *th.get("dedupe_families", [])]
        ]
        return merge_families(dets, families, float(th["nms_iou"])) if families else dets
