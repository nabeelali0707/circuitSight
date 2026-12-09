"""Second look at LED/diode proposals (ADR-0013, ask-only policy).

The detector finds LEDs unreliably (real recall about 0.53 on dev), and it confuses them with
plain diodes. A small crop classifier (0.42 M parameters, CPU, a few ms per crop) looks at each
proposal again and says diode / led / none. `decide` then applies the "abstain over guess" rule:

* the classifier says "none" (p >= none_threshold)     -> drop the proposal
* detector score >= accept_score and the classifier is confident (> 0.5 + band) -> accept its label
* anything else                                          -> ask the student (LED, diode or neither)

The student is never blamed: the questions are phrased as reading limits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from PIL import Image

from app.config import REPO_ROOT, thresholds

U8 = npt.NDArray[np.uint8]
BBox = tuple[float, float, float, float]
Call = Literal["led", "diode", "drop", "ask"]


@dataclass(frozen=True)
class SecondLookDecision:
    call: Call
    p_diode: float
    p_led: float
    p_none: float


def square_crop(rgb: U8, box: BBox, pad: float, size: int) -> U8:
    """Square crop around the box centre (side = longest side * (1 + 2 pad)), resized to size.

    Same geometry as `training/second_look_crops.square_crop` (white fill outside the image).
    """
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(1, int(round(side)))
    img = Image.fromarray(rgb)
    canvas = Image.new("RGB", (s, s), (255, 255, 255))
    _paste_clipped(canvas, img, left, top, s)
    return np.asarray(canvas.resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint8)


def _paste_clipped(canvas: Image.Image, img: Image.Image, left: int, top: int, s: int) -> None:
    sx1, sy1 = max(left, 0), max(top, 0)
    sx2, sy2 = min(left + s, img.width), min(top + s, img.height)
    if sx2 > sx1 and sy2 > sy1:
        canvas.paste(img.crop((sx1, sy1, sx2, sy2)), (sx1 - left, sy1 - top))


def decide(
    probs: tuple[float, float, float],
    det_score: float,
    *,
    accept_score: float,
    band: float,
    none_threshold: float,
) -> SecondLookDecision:
    """probs are (p_diode, p_led, p_none), the classifier's class order."""
    pd, pl, pn = probs
    if pn >= none_threshold:
        call: Call = "drop"
    elif det_score >= accept_score and pl >= 0.5 + band and pl > pd:
        call = "led"
    elif det_score >= accept_score and pd >= 0.5 + band and pd > pl:
        call = "diode"
    else:
        call = "ask"
    return SecondLookDecision(call, pd, pl, pn)


class SecondLook:
    """ONNX crop classifier plus the thresholds from config/thresholds.yaml (`second_look`)."""

    def __init__(self, session: Any, classes: list[str], size: int, pad: float, tag: str) -> None:
        if classes != ["diode", "led", "none"]:
            raise ValueError(f"unexpected second-look classes {classes}")
        self.session = session
        self.size = size
        self.pad = pad
        self.tag = tag

    @classmethod
    def load(cls, path: str | None = None) -> SecondLook | None:
        import os

        p = Path(path or os.environ.get("SECOND_LOOK_ONNX") or "")
        if not p.name:
            p = REPO_ROOT / "models" / "second_look_led_diode_none.onnx"
        meta = p.with_suffix(".json")
        if not p.exists() or not meta.exists():
            return None
        import onnxruntime as ort

        info = json.loads(meta.read_text(encoding="utf-8"))
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        return cls(
            sess, info["classes"], int(info["size"]), float(info["pad"]), info["sha256"][:12]
        )

    def probabilities(self, rgb: U8, boxes: list[BBox]) -> list[tuple[float, float, float]]:
        if not boxes:
            return []
        crops = np.stack([square_crop(rgb, b, self.pad, self.size) for b in boxes])
        x = (crops.astype(np.float32) / 255.0 - 0.5) / 0.25
        x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        logits = self.session.run(None, {self.session.get_inputs()[0].name: x})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        return [(float(a), float(b), float(c)) for a, b, c in p]

    def look(self, rgb: U8, boxes: list[BBox], scores: list[float]) -> list[SecondLookDecision]:
        cfg = thresholds()["second_look"]
        return [
            decide(
                p,
                s,
                accept_score=float(cfg["accept_score"]),
                band=float(cfg["confident_band"]),
                none_threshold=float(cfg["none_threshold"]),
            )
            for p, s in zip(self.probabilities(rgb, boxes), scores, strict=True)
        ]
