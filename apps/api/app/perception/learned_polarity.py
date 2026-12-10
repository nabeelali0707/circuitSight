"""Learned polarity vote (B3, ADR-0015): a 0.42 M-parameter CNN reads which side of an
axis-normalised crop holds the cathode / negative terminal.

Trained on CGHD rotation labels (exact direction per symbol) for LEDs, diodes, batteries and
polarized capacitors. On held-out drafters it answered 90% of symbols at confidence >= 0.9 with
0 wrong in 1,496, where the geometry votes answered 34% with 43 wrong (docs/research/
polarity-learned.md). Like every vote it only proposes: `polarity.decide` never lets it override a
confident disagreeing vote, and anything unsettled goes to the student.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from app.config import REPO_ROOT

U8 = npt.NDArray[np.uint8]
SUPPORTED = ("led", "diode", "battery")  # plus `capacitor` when the detector said polarized


class LearnedPolarity:
    def __init__(self, session: Any, size: int, tag: str) -> None:
        self.session = session
        self.size = size
        self.tag = tag

    @classmethod
    def load(cls, path: str | None = None) -> LearnedPolarity | None:
        import os

        p = Path(
            path or os.environ.get("POLARITY_ONNX") or REPO_ROOT / "models" / "polarity_cnn.onnx"
        )
        meta = p.with_suffix(".json")
        if not p.exists() or not meta.exists():
            return None
        import onnxruntime as ort

        info = json.loads(meta.read_text(encoding="utf-8"))
        if info["classes"] != ["left", "right"]:
            raise ValueError(f"unexpected polarity classes {info['classes']}")
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        return cls(sess, int(info["size"]), info["sha256"][:12])

    def read(self, crop: U8) -> tuple[str, float]:
        """crop: axis-normalised RGB (`normalized_rgb_crop`). Returns (side, confidence)."""
        if crop.size == 0:
            return "unsure", 0.0
        img = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = (img.astype(np.float32) / 255.0 - 0.5) / 0.25
        batch = np.stack([x, x[:, ::-1]]).transpose(0, 3, 1, 2)  # as drawn + mirrored
        logits = self.session.run(
            None, {self.session.get_inputs()[0].name: np.ascontiguousarray(batch)}
        )[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        p_right = float((p[0, 1] + p[1, 0]) / 2)  # the mirrored crop swaps the label
        return ("right", p_right) if p_right >= 0.5 else ("left", 1.0 - p_right)
