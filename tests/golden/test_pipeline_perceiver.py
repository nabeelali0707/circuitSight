"""End-to-end perception on a synthetic drawing with a fake detector (docs/05 §2-5)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from app.graph.perceiver import PipelinePerceiver, components_from_detections
from app.perception.detect import Detection
from app.perception.netlist import PerceptionError, build_netlist
from app.perception.preprocess import Preprocessed
from app.sim import simulate
from app.sim.checks import run_checks

from tests.golden.test_polarity import draw_battery, draw_diode

H, W = 600, 800


class FakeDetector:
    weights_hash = "fake0001"

    def __init__(self, dets: list[Detection]) -> None:
        self.dets = dets

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        return list(self.dets)


def led_loop(led_cathode: str) -> tuple[Preprocessed, list[Detection]]:
    """Battery (left, + on top) -> R1 (top) -> LED (right, vertical) -> back to battery."""
    img = np.zeros((H, W), np.uint8)
    # battery drawn vertically: transpose a horizontal drawing into place
    tmp = np.zeros((W, H), np.uint8)
    b_box_h = draw_battery(tmp, 300, 120, neg="right")  # in tmp: horizontal, + left
    img |= tmp.T[:H, :W]
    bx1, by1, bx2, by2 = b_box_h
    v_box = (by1, bx1, by2, bx2)  # transposed bbox: + (left in tmp) becomes top
    # resistor on top wire
    r_box = (330, 80, 450, 120)
    cv2.rectangle(img, (340, 88), (440, 112), 1, 3)
    d_box = draw_diode(img, 650, 300, led_cathode, axis="v")
    # wires (battery terminals at x=120, y=210 (top) / y=390 (bottom))
    for p, q in [
        ((120, 210), (120, 100)),
        ((120, 100), (340, 100)),
        ((440, 100), (650, 100)),
        ((650, 100), (650, 190)),
        ((650, 410), (650, 520)),
        ((650, 520), (120, 520)),
        ((120, 520), (120, 390)),
    ]:
        cv2.line(img, p, q, 1, 3)
    # value label next to R1, crossing nothing
    cv2.putText(img, "220", (360, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1, 2)
    ink = img.astype(bool)
    rgb = np.repeat((255 - img * 255)[..., None], 3, axis=2).astype(np.uint8)
    pp = Preprocessed(rgb=rgb, gray=rgb[..., 0], ink=ink, homography=np.eye(3), quality={})
    dets = [
        Detection("battery", 0.9, tuple(float(v) for v in v_box)),
        Detection("resistor", 0.92, r_box),
        Detection("led", 0.88, tuple(float(v) for v in d_box)),
        Detection("text", 0.8, (355, 48, 410, 76)),
    ]
    return pp, dets


def test_ids_in_reading_order() -> None:
    dets = [
        Detection("resistor", 0.9, (500, 100, 600, 130)),
        Detection("resistor", 0.9, (100, 100, 200, 130)),
        Detection("led", 0.9, (300, 400, 340, 480)),
        Detection("text", 0.9, (0, 0, 10, 10)),
    ]
    comps, texts = components_from_detections(dets)
    assert [(c.id, c.bbox[0]) for c in comps] == [("R1", 100), ("R2", 500), ("D1", 300)]
    assert len(texts) == 1
    with pytest.raises(PerceptionError):
        components_from_detections([Detection("other", 0.9, (0, 0, 5, 5))])


@pytest.mark.parametrize("cathode,reversed_led", [("right", False), ("left", True)])
def test_led_loop_end_to_end(cathode: str, reversed_led: bool, monkeypatch) -> None:
    monkeypatch.setenv("NGSPICE_BIN", "no-ngspice-here")
    pp, dets = led_loop(cathode)  # "right" in vertical axis = cathode at the bottom
    out = PipelinePerceiver(detector=FakeDetector(dets)).perceive(pp)
    by = {c.id: c for c in out.components}
    assert set(by) == {"V1", "R1", "D1"}
    assert by["V1"].axis == "vertical" and by["D1"].axis == "vertical"
    assert out.ambiguities == [], [a.question for a in out.ambiguities]
    assert {frozenset(g) for g in out.wire_groups} == {
        frozenset({"V1.pos", "R1.a"}),
        frozenset({"R1.b", "D1.anode" if not reversed_led else "D1.cathode"}),
        frozenset({"D1.cathode" if not reversed_led else "D1.anode", "V1.neg"}),
    }
    assert out.versions["detector"] == "fake0001"

    # values would come from the VLM; set them to exercise the simulator + checks
    comps = [
        c.model_copy(update={"value_si": {"V1": 9.0, "R1": 220.0}.get(c.id)})
        for c in out.components
    ]
    nl = build_netlist(comps, out.wire_groups).netlist
    checks = {v.check_id for v in run_checks(nl, simulate(nl))}
    assert ("C04_LED_REVERSED" in checks) is reversed_led


def test_no_detector_abstains_honestly(monkeypatch) -> None:
    monkeypatch.setenv("DETECTOR_ONNX", "does-not-exist.onnx")
    pp, _ = led_loop("right")
    with pytest.raises(PerceptionError, match="detector model not installed"):
        PipelinePerceiver().perceive(pp)


def test_switch_without_reader_becomes_question() -> None:
    pp, dets = led_loop("right")
    dets = dets + [Detection("switch", 0.9, (200, 500, 260, 540))]
    out = PipelinePerceiver(detector=FakeDetector(dets)).perceive(pp)
    sw = [a for a in out.ambiguities if a.kind == "component_class"]
    assert len(sw) == 1 and sw[0].options == ["switch_open", "switch_closed"]
    assert "couldn't" in sw[0].question


def test_close_led_diode_call_becomes_a_question() -> None:
    from app.graph.perceiver import led_diode_ambiguities

    comps, _ = components_from_detections(
        [
            Detection("led", 0.6, (0, 0, 20, 40), alt=("diode", 0.4)),
            Detection("diode", 0.9, (100, 0, 120, 40), alt=("led", 0.1)),
            Detection("resistor", 0.9, (200, 0, 260, 20), alt=("led", 0.8)),
        ]
    )
    dets = [
        Detection("led", 0.6, (0, 0, 20, 40), alt=("diode", 0.4)),
        Detection("diode", 0.9, (100, 0, 120, 40), alt=("led", 0.1)),
        Detection("resistor", 0.9, (200, 0, 260, 20), alt=("led", 0.8)),
    ]
    ambs = led_diode_ambiguities(comps, dets)
    assert [a.component for a in ambs] == ["D1"]
    assert ambs[0].options == ["led", "diode"] and ambs[0].kind == "component_class"
    assert "couldn't tell" in ambs[0].question  # blame the ink, not the student
