"""Detector output decoding: per-class thresholds, runner-up class, LED/diode family merge."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from app.perception import detect as dm
from app.perception.detect import Detection, Detector, decode, merge_families

CLASSES = ["resistor", "led", "diode", "other"]


def classic(rows: list[tuple[tuple[float, float, float, float], list[float]]]) -> np.ndarray:
    """(1, 4 + nc, anchors) from (cx, cy, w, h) and per-class scores."""
    cols = [list(box) + scores for box, scores in rows]
    return np.asarray(cols, dtype=np.float64).T[None]


def test_decode_keeps_runner_up_class() -> None:
    out = classic([((100, 100, 20, 20), [0.0, 0.30, 0.25, 0.0])])
    (ci, score, box, ai, ascore) = decode(out, CLASSES, conf=0.2, iou=0.5)[0]
    assert (CLASSES[ci], CLASSES[ai]) == ("led", "diode")
    assert score == pytest.approx(0.30) and ascore == pytest.approx(0.25)
    assert box.tolist() == [90, 90, 110, 110]


def test_decode_end_to_end_has_no_runner_up() -> None:
    out = np.asarray([[[1, 2, 3, 4, 0.9, 1]]], dtype=np.float64)
    assert decode(out, CLASSES, 0.5, 0.5)[0][3:] == (-1, 0.0)


def test_merge_families_keeps_one_box_and_records_the_loser() -> None:
    led = Detection("led", 0.4, (0, 0, 10, 10))
    diode = Detection("diode", 0.36, (1, 0, 11, 10))
    res = Detection("resistor", 0.9, (0, 0, 10, 10))
    far = Detection("diode", 0.8, (100, 100, 110, 110))
    out = merge_families([led, diode, res, far], [["led", "diode"]], 0.5)
    assert sorted(d.cls for d in out) == ["diode", "led", "resistor"]
    kept = next(d for d in out if d.cls == "led")
    assert kept.alt == ("diode", 0.36)
    assert next(d for d in out if d.cls == "diode").bbox == far.bbox


def test_plain_and_polarized_capacitor_on_one_symbol_become_one_component() -> None:
    """B4c/B6: the detector fired both capacitor classes at 0.68 on one symbol (two components)."""
    plain = Detection("capacitor", 0.68, (994, 316, 1072, 376))
    pol = Detection("capacitor_polarized", 0.679, (993, 318, 1071, 374))
    other = Detection("capacitor", 0.7, (300, 300, 380, 360))
    out = merge_families([plain, pol, other], [["capacitor", "capacitor_polarized"]], 0.5)
    assert len(out) == 2
    kept = next(d for d in out if d.bbox[0] > 900)
    assert kept.cls == "capacitor" and kept.alt == ("capacitor_polarized", 0.679)


def test_shipped_config_merges_capacitors_without_widening_the_second_look() -> None:
    from app.config import thresholds

    det = thresholds()["detect"]
    assert ["capacitor", "capacitor_polarized"] in det["dedupe_families"]
    assert all("capacitor" not in fam for fam in det["class_families"])


class FakeSession:
    def __init__(self, out: np.ndarray) -> None:
        self.out = out

    def get_inputs(self) -> list[Any]:
        return [type("I", (), {"name": "images", "shape": [1, 3, 64, 64]})()]

    def run(self, _names: Any, _feed: Any) -> list[np.ndarray]:
        return [self.out]


def _th(per_class: dict[str, float], families: list[list[str]] | None = None) -> dict[str, Any]:
    return {
        "detect": {
            "default_conf": 0.35,
            "nms_iou": 0.5,
            "per_class_conf": per_class,
            "class_families": families if families is not None else [["led", "diode"]],
        }
    }


def test_per_class_threshold_can_sit_below_default(monkeypatch) -> None:
    out = classic([((32, 32, 8, 8), [0.0, 0.0, 0.28, 0.0]), ((10, 10, 8, 8), [0.30, 0, 0, 0])])
    det = Detector(FakeSession(out), CLASSES, 64, "x")
    monkeypatch.setattr(dm, "thresholds", lambda: _th({}))
    assert det.detect(np.zeros((64, 64, 3), np.uint8)) == []
    monkeypatch.setattr(dm, "thresholds", lambda: _th({"diode": 0.25}))
    found = det.detect(np.zeros((64, 64, 3), np.uint8))
    assert [d.cls for d in found] == ["diode"]  # resistor at 0.30 still below its 0.35 default


def test_detect_reports_runner_up_and_merges_led_diode(monkeypatch) -> None:
    out = classic(
        [((32, 32, 10, 10), [0.0, 0.50, 0.40, 0.0]), ((33, 32, 10, 10), [0.0, 0.10, 0.45, 0.0])]
    )
    det = Detector(FakeSession(out), CLASSES, 64, "x")
    monkeypatch.setattr(dm, "thresholds", lambda: _th({}))
    (d,) = det.detect(np.zeros((64, 64, 3), np.uint8))
    assert d.cls == "led" and d.alt == ("diode", 0.45)
