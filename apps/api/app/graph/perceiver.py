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
from app.perception.readers import ValueReading, assign_labels, crop_box, decide_value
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
ValueReader = Callable[[np.ndarray], ValueReading]  # label crop -> literal transcription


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


def led_diode_ambiguities(comps: list[Component], dets: list[Detection]) -> list[Ambiguity]:
    """Ask when the detector's LED/diode call is close (docs/05; truth contract rule 3).

    LED and diode differ in forward voltage and in which checks apply, so a near tie is a
    question for the student, phrased as a reading limit, never a silent pick.
    """
    th = thresholds()
    ratio = float(th["detect"].get("led_diode_tie_ratio", 0.5))
    impact = float(th["impact"].get("led_vs_diode", 0.8))
    by_box = {d.bbox: d for d in dets}
    ambs: list[Ambiguity] = []
    for c in comps:
        d = by_box.get(c.bbox)
        if d is None or d.cls not in ("led", "diode") or d.alt is None:
            continue
        other, score = d.alt
        if other not in ("led", "diode") or other == d.cls or score < ratio * d.conf:
            continue
        ambs.append(
            Ambiguity(
                id=f"class:{c.id}",
                kind="component_class",
                region=c.bbox,
                question=(
                    f"I couldn't tell if {c.id} is drawn as an LED or a plain diode. Which is it?"
                ),
                options=["led", "diode"],
                impact=impact,
                component=c.id,
            )
        )
    return ambs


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


def _read_values(
    comps: list[Component],
    texts: list[Detection],
    pp: Preprocessed,
    reader: ValueReader | None,
) -> tuple[list[Component], list[Ambiguity], list[str]]:
    """Assign value labels to components and read them; unreadable labels become questions."""
    th = thresholds()
    labels = assign_labels(comps, [t.bbox for t in texts])
    if not labels:
        return comps, [], []
    if reader is None:
        return comps, [], ["value labels not read (no VLM configured): numeric checks skipped"]
    accept = float(th["value_read_accept"])
    impact = float(th["impact"]["value_unreadable_needed"])
    out: list[Component] = []
    ambs: list[Ambiguity] = []
    for c in comps:
        box = labels.get(c.id)
        if box is None:
            out.append(c)
            continue
        decision = decide_value(c.kind, reader(crop_box(pp.rgb, box)), accept)
        out.append(
            c.model_copy(update={"value_text": decision.value_text, "value_si": decision.value_si})
        )
        if decision.unreadable:
            ambs.append(
                Ambiguity(
                    id=f"value:{c.id}",
                    kind="value_unreadable",
                    region=box,
                    question=f"I couldn't read the value next to {c.id}. What does it say?",
                    options=[],  # free text, parsed with sim/values.py
                    impact=impact,
                    component=c.id,
                )
            )
    return out, ambs, []


class PipelinePerceiver:
    """detect -> components/IDs -> axis/terminals/polarity -> switches/values -> wires."""

    def __init__(
        self,
        detector: DetectorLike | None = None,
        voter: CropVoter | None = None,
        switch_reader: SwitchReader | None = None,
        value_reader: ValueReader | None = None,
        mirror_vote: bool = True,
    ) -> None:
        self._detector = detector
        self.voter = voter
        self.switch_reader = switch_reader
        self.value_reader = value_reader
        self.mirror_vote = mirror_vote

    @classmethod
    def from_env(cls) -> PipelinePerceiver:
        """Use the "fast" LLM tier for crop reads when one is configured, else geometry only."""
        from app.llm.client import get_client
        from app.perception.readers import VLMReaders

        client = get_client("fast")
        if client is None:
            return cls()
        r = VLMReaders(client)
        return cls(voter=r.polarity, switch_reader=r.switch, value_reader=r.value)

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
        dets = detector.detect(pp.rgb)
        comps, texts = components_from_detections(dets)
        class_ambs = led_diode_ambiguities(comps, dets)
        n_real = len([c for c in comps if c.kind not in ("ground", "junction")])
        if n_real < int(thresholds()["detect"]["min_components"]):
            raise PerceptionError("I found fewer than two components")

        ink = _mask_boxes(pp.ink, [t.bbox for t in texts])  # value labels are not wires
        pol = assign_terminals(comps, ink, pp.rgb, self.voter, mirror=self.mirror_vote)
        comps, sw_ambs = _switch_ambiguities(pol.components, pp, self.switch_reader)
        comps, val_ambs, val_issues = _read_values(comps, texts, pp, self.value_reader)
        wires = trace_wires(ink, comps)

        issues = [f"unattached terminal {t}" for t in wires.unattached] + val_issues
        return PerceptionOutput(
            components=comps,
            wire_groups=wires.groups,
            ambiguities=class_ambs + pol.ambiguities + sw_ambs + val_ambs + wires.ambiguities,
            issues=issues,
            versions={
                "detector": getattr(detector, "weights_hash", "unknown"),
                "polarity": "geo-v1" + ("+vlm" if self.voter else ""),
                "values": "vlm-v1" if self.value_reader else "none",
                "wires": "skeleton-v1",
            },
        )
