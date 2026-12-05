"""training/verify_onnx.py: layout detection, box comparison and the end-to-end check flow."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from app.perception import detect

from training import verify_onnx as v

ROOT = Path(__file__).resolve().parents[2]
CLASSES = list(
    yaml.safe_load((ROOT / "training" / "class_map.yaml").read_text(encoding="utf-8"))["v1_classes"]
)


def test_output_layout() -> None:
    assert v.output_layout([1, 4 + 14, 8400], 14) == "classic"
    assert v.output_layout([1, 300, 6], 14) == "end2end"
    assert v.output_layout([1, 7, 8400], 14).startswith("unknown")


def test_metadata_names() -> None:
    assert v.metadata_names({"names": "{0: 'resistor', 1: 'led'}"}) == ["resistor", "led"]
    assert v.metadata_names({}) is None


def test_compare_matches_and_tolerances() -> None:
    ref = [
        {"cls": "led", "conf": 0.9, "xyxy": [10, 10, 50, 50]},
        {"cls": "resistor", "conf": 0.8, "xyxy": [100, 10, 160, 40]},
        {"cls": "diode", "conf": 0.37, "xyxy": [0, 0, 5, 5]},  # near the cut-off: ignored
    ]
    ours = [
        {"cls": "led", "conf": 0.88, "xyxy": [10.5, 10, 50, 50.5]},
        {"cls": "resistor", "conf": 0.8, "xyxy": [100, 10, 160, 40]},
    ]
    c = v.compare(ours, ref, min_conf=0.35)
    assert c == {**c, "ref": 2, "ours": 2, "matched": 2, "missing": 0, "extra": 0}
    assert c["worst_iou"] > 0.95 and c["worst_dconf"] == pytest.approx(0.02)
    # wrong class, shifted box, or a big score change are not matches
    bad = [
        {"cls": "diode", "conf": 0.9, "xyxy": [10, 10, 50, 50]},
        {"cls": "resistor", "conf": 0.8, "xyxy": [120, 10, 180, 40]},
    ]
    assert v.compare(bad, ref, min_conf=0.35)["matched"] == 0
    drift = [{**ours[0], "conf": 0.7}, ours[1]]
    assert v.compare(drift, ref, min_conf=0.35)["matched"] == 1


class _Session:
    """Fake onnxruntime session returning one classic-layout box."""

    def __init__(self, names: list[str]) -> None:
        self.names = names

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="images", shape=[1, 3, 640, 640])]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(shape=[1, 4 + len(CLASSES), 8400])]

    def get_modelmeta(self) -> SimpleNamespace:
        meta = {"names": repr(dict(enumerate(self.names)))}
        return SimpleNamespace(custom_metadata_map=meta)

    def run(self, _out: object, _feed: object) -> list[np.ndarray]:
        arr = np.zeros((1, 4 + len(CLASSES), 8400), np.float32)
        arr[0, :4, 0] = [320, 320, 64, 64]  # letterbox pixels, cx cy w h
        arr[0, 4 + CLASSES.index("led"), 0] = 0.9
        return [arr]


@pytest.mark.parametrize("names_ok", [True, False])
def test_run_end_to_end(tmp_path: Path, monkeypatch, names_ok: bool) -> None:
    names = CLASSES if names_ok else list(reversed(CLASSES))
    det = detect.Detector(_Session(names), CLASSES, 640, "abc123abc123")
    monkeypatch.setattr(detect.Detector, "load", classmethod(lambda cls, p=None: det))
    img = np.full((640, 640, 3), 255, np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), img)
    ref = {
        "conf": 0.25,
        "iou": 0.5,
        "onnx_sha256": "abc123abc123ffff",
        "images": {"a.png": [{"cls": "led", "conf": 0.9, "xyxy": [288, 288, 352, 352]}]},
    }
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    rc = v.run(tmp_path / "m.onnx", tmp_path, tmp_path / "ref.json", 0.9, 0.05, 0.95)
    assert rc == (0 if names_ok else 1)
