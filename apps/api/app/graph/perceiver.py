"""Pluggable perception front end: preprocessed image -> components, wire groups, ambiguities.

The default `PipelinePerceiver` chains detect -> polarity -> wires (docs/05 §2-4). Without a
trained detector (Gate G1) it raises PerceptionError, which the graph turns into an honest
abstention ("blame the ink, not the student"). Tests and the eval harness inject their own
detector or perceiver.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.config import thresholds
from app.perception.detect import Detection
from app.perception.netlist import PerceptionError
from app.perception.polarity import CropVoter, assign_terminals
from app.perception.preprocess import Preprocessed
from app.perception.wires import trace_wires
from app.schemas import Ambiguity, Component, ComponentKind

# detector class -> (component kind, id prefix); classes not listed are handled specially
CLASS_KIND: dict[str, tuple[ComponentKind, str]] = {
    "resistor": ("resistor", "R"),
    "dc_source": ("dc_source", "V"),
    "battery": ("battery", "V"),
    "led": ("led", "D"),
    "diode": ("diode", "D"),
    "switch": ("switch_open", "S"),  # state decided below (VLM crop or the student)
    "lamp": ("lamp", "LMP"),  # SPICE keeps L for inductors (docs/13 §4)
    "capacitor": ("capacitor", "C"),
    "capacitor_polarized": ("capacitor", "C"),
    "ground": ("ground", "GND"),
    "junction": ("junction", "J"),
}
NON_COMPONENT = {"text", "crossover"}

SwitchReader = Callable[[np.ndarray], tuple[str, float]]  # crop -> ("open"|"closed"|"unsure", c)


@dataclass
class PerceptionOutput:
    components: list[Component]
    wire_groups: list[set[str]]
    ambiguities: list[Ambiguity] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)


class Perceiver(Protocol):
    def perceive(self, pp: Preprocessed) -> PerceptionOutput: ...


class DetectorLike(Protocol):
    weights_hash: str

    def detect(self, rgb: np.ndarray) -> list[Detection]: ...


def components_from_detections(dets: list[Detection]) -> tuple[list[Component], list[Detection]]:
    """Map detections to components with stable reading-order IDs (R1, R2, D1, ...).

    Returns (components, text boxes). Raises PerceptionError on an unsupported symbol: we cannot
    simulate what we cannot name, and that is a reading limit, never a student error.
    """
    others = [
        d
        for d in dets
        if d.cls == "other" or (d.cls not in CLASS_KIND and d.cls not in NON_COMPONENT)
    ]
    if others:
        raise PerceptionError("there is a symbol I don't support yet")
    texts = [d for d in dets if d.cls == "text"]
    parts = sorted(
        (d for d in dets if d.cls in CLASS_KIND),
        key=lambda d: (round((d.bbox[1] + d.bbox[3]) / 2 / 40), (d.bbox[0] + d.bbox[2]) / 2),
    )
    counters: dict[str, int] = {}
    comps: list[Component] = []
    for d in parts:
        kind, prefix = CLASS_KIND[d.cls]
        counters[prefix] = counters.get(prefix, 0) + 1
        comps.append(
            Component(
                id=f"{prefix}{counters[prefix]}",
                kind=kind,
                bbox=d.bbox,
                det_conf=round(d.conf, 4),
                polarized=d.cls == "capacitor_polarized",
            )
        )
    return comps, texts


def _mask_boxes(ink: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    out = ink.copy()
    h, w = out.shape
    for x1, y1, x2, y2 in boxes:
        out[max(0, int(y1)) : min(h, int(y2) + 1), max(0, int(x1)) : min(w, int(x2) + 1)] = False
    return out


def _switch_ambiguities(
    comps: list[Component], pp: Preprocessed, reader: SwitchReader | None
) -> tuple[list[Component], list[Ambiguity]]:
    impact = float(thresholds()["impact"].get("switch_state", 0.5))
    out: list[Component] = []
    ambs: list[Ambiguity] = []
    for c in comps:
        if c.kind not in ("switch_open", "switch_closed"):
            out.append(c)
            continue
        state, conf = ("unsure", 0.0)
        if reader is not None:
            x1, y1, x2, y2 = (int(v) for v in c.bbox)
            state, conf = reader(pp.rgb[max(0, y1) : y2 + 1, max(0, x1) : x2 + 1])
        if state in ("open", "closed") and conf >= float(thresholds()["polarity_accept"]):
            out.append(c.model_copy(update={"kind": f"switch_{state}"}))
            continue
        out.append(c)
        ambs.append(
            Ambiguity(
                id=f"switch:{c.id}",
                kind="component_class",
                region=c.bbox,
                question=f"I couldn't tell if switch {c.id} is drawn open or closed. Which is it?",
                options=["switch_open", "switch_closed"],
                impact=impact,
                component=c.id,
            )
        )
    return out, ambs


class PipelinePerceiver:
    """detect -> components/IDs -> axis/terminals/polarity -> wire tracing."""

    def __init__(
        self,
        detector: DetectorLike | None = None,
        voter: CropVoter | None = None,
        switch_reader: SwitchReader | None = None,
    ) -> None:
        self._detector = detector
        self.voter = voter
        self.switch_reader = switch_reader

    def _get_detector(self) -> DetectorLike:
        if self._detector is None:
            from app.perception.detect import Detector  # heavy import (onnxruntime) on demand

            det = Detector.load()
            if det is None:
                raise PerceptionError("detector model not installed")
            self._detector = det
        return self._detector

    def perceive(self, pp: Preprocessed) -> PerceptionOutput:
        detector = self._get_detector()
        comps, texts = components_from_detections(detector.detect(pp.rgb))
        n_real = len([c for c in comps if c.kind not in ("ground", "junction")])
        if n_real < int(thresholds()["detect"]["min_components"]):
            raise PerceptionError("I found fewer than two components")

        ink = _mask_boxes(pp.ink, [t.bbox for t in texts])  # value labels are not wires
        pol = assign_terminals(comps, ink, pp.rgb, self.voter)
        comps, sw_ambs = _switch_ambiguities(pol.components, pp, self.switch_reader)
        wires = trace_wires(ink, comps)

        issues = [f"unattached terminal {t}" for t in wires.unattached]
        return PerceptionOutput(
            components=comps,
            wire_groups=wires.groups,
            ambiguities=pol.ambiguities + sw_ambs + wires.ambiguities,
            issues=issues,
            versions={
                "detector": getattr(detector, "weights_hash", "unknown"),
                "polarity": "geo-v1" + ("+vlm" if self.voter else ""),
                "wires": "skeleton-v1",
            },
        )
