"""VLM crop readers (docs/05 §3.2-3.4) and value-label assignment (docs/05 §3.3).

Every reader sends ONE tight PNG crop of a symbol or a label, never the whole photo, so no
faces or names leave the device (docs/16). Any provider failure degrades to "unsure" with zero
confidence, which the decision rules turn into a question for the student: never a guess.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt
import structlog
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

from app.llm.client import LLMClient, LLMUnavailable
from app.perception.polarity import Side
from app.schemas import BBox, Component
from app.sim.values import ValueParseError, parse_value, unit_for_kind

log = structlog.get_logger()
U8 = npt.NDArray[np.uint8]


class PolarityOut(BaseModel):
    cathode_side: Literal["left", "right", "unsure"]
    confidence: float = Field(ge=0.0, le=1.0)
    symbol: Literal["led", "diode", "battery", "dc_source", "polarized_cap", "other"]


class ValueOut(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    legible: bool


class SwitchOut(BaseModel):
    state: Literal["open", "closed", "unsure"]
    confidence: float = Field(ge=0.0, le=1.0)


def png_bytes(crop: U8) -> bytes:
    arr = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise ValueError("could not encode crop")
    return buf.tobytes()


@dataclass(frozen=True)
class ValueReading:
    text: str
    confidence: float
    legible: bool


class VLMReaders:
    """Adapters from crops to the perceiver's injectable callables."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def polarity(self, crop: U8, kind: str) -> tuple[Side, float]:
        try:
            out = self.client.complete("polarity_crop", {}, PolarityOut, images=[png_bytes(crop)])
        except (LLMUnavailable, ValueError) as exc:
            log.warning("vlm_polarity_failed", kind=kind, error=type(exc).__name__)
            return "unsure", 0.0
        return out.cathode_side, out.confidence

    def switch(self, crop: U8) -> tuple[str, float]:
        try:
            out = self.client.complete("switch_crop", {}, SwitchOut, images=[png_bytes(crop)])
        except (LLMUnavailable, ValueError) as exc:
            log.warning("vlm_switch_failed", error=type(exc).__name__)
            return "unsure", 0.0
        return out.state, out.confidence

    def value(self, crop: U8) -> ValueReading:
        try:
            out = self.client.complete("value_crop", {}, ValueOut, images=[png_bytes(crop)])
        except (LLMUnavailable, ValueError) as exc:
            log.warning("vlm_value_failed", error=type(exc).__name__)
            return ValueReading("", 0.0, False)
        return ValueReading(out.text.strip(), out.confidence, out.legible)


# ------------------------------------------------------------------ value labels

VALUE_KINDS = frozenset({"resistor", "battery", "dc_source", "lamp", "capacitor"})


def _center(b: BBox) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _box_distance(a: BBox, b: BBox) -> float:
    """Gap between two boxes (0 when they overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def assign_labels(
    components: list[Component], text_boxes: list[BBox], max_gap_scale: float = 1.0
) -> dict[str, BBox]:
    """Assign each text box to at most one value-bearing component (Hungarian on box gaps).

    A label may sit at most `max_gap_scale` x the component's longer side away from its box.
    """
    comps = [c for c in components if c.kind in VALUE_KINDS]
    if not comps or not text_boxes:
        return {}
    big = 1e9
    cost = np.full((len(comps), len(text_boxes)), big)
    for i, c in enumerate(comps):
        reach = max_gap_scale * max(c.bbox[2] - c.bbox[0], c.bbox[3] - c.bbox[1])
        for j, t in enumerate(text_boxes):
            gap = _box_distance(c.bbox, t)
            if gap <= reach:
                cost[i, j] = gap + 1e-3 * math.dist(_center(c.bbox), _center(t))
    rows, cols = linear_sum_assignment(cost)
    return {comps[i].id: text_boxes[j] for i, j in zip(rows, cols, strict=True) if cost[i, j] < big}


def crop_box(rgb: U8, box: BBox, pad: float = 0.15) -> U8:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
    c, d = min(w, int(math.ceil(x2 + px)) + 1), min(h, int(math.ceil(y2 + py)) + 1)
    return np.ascontiguousarray(rgb[b:d, a:c])


@dataclass(frozen=True)
class ValueDecision:
    value_text: str | None
    value_si: float | None
    unreadable: bool  # a label exists but could not be read/parsed confidently


def decide_value(kind: str, reading: ValueReading, accept: float) -> ValueDecision:
    if not reading.legible or not reading.text or reading.confidence < accept:
        return ValueDecision(reading.text or None, None, True)
    try:
        parsed = parse_value(reading.text)
    except ValueParseError:
        return ValueDecision(reading.text, None, True)
    expect = unit_for_kind(kind)
    if parsed.unit is not None and expect is not None and parsed.unit != expect:
        return ValueDecision(reading.text, None, True)  # "9V" next to a resistor: ask
    return ValueDecision(reading.text, parsed.value, False)


__all__ = [
    "VALUE_KINDS",
    "ValueDecision",
    "ValueReading",
    "VLMReaders",
    "assign_labels",
    "crop_box",
    "decide_value",
    "png_bytes",
]
