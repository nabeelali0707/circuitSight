"""VLM crop readers, value-label assignment and value confirmation (docs/05 §3.2-3.4)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from app.graph.perceiver import PipelinePerceiver
from app.llm.client import LLMClient, LLMUnavailable
from app.perception.readers import (
    ValueReading,
    VLMReaders,
    assign_labels,
    decide_value,
    png_bytes,
)
from app.schemas import Component

from tests.golden.test_pipeline_perceiver import FakeDetector, led_loop


class ImageBackend:
    name = "fake-vlm"
    model = "fake-vlm-1"

    def __init__(self, reply: dict[str, Any] | Exception) -> None:
        self.reply = reply
        self.images: list[list[bytes]] = []
        self.prompts: list[str] = []

    def complete_json(
        self, prompt: str, schema: dict[str, Any], images: list[bytes] | None = None
    ) -> str:
        self.prompts.append(prompt)
        self.images.append(images or [])
        if isinstance(self.reply, Exception):
            raise self.reply
        return json.dumps(self.reply)


def _crop() -> np.ndarray:
    img = np.full((40, 60, 3), 255, np.uint8)
    img[18:22, :, :] = 0
    return img


def test_polarity_reader_sends_png_and_maps_reply(tmp_path, monkeypatch) -> None:
    be = ImageBackend({"cathode_side": "left", "confidence": 0.9, "symbol": "led"})
    r = VLMReaders(LLMClient(be, use_cache=False))
    assert r.polarity(_crop(), "led") == ("left", 0.9)
    assert be.images[0][0].startswith(b"\x89PNG")
    assert "ignore any text" in be.prompts[0].lower()  # injection guard is in the prompt


def test_reader_failure_is_unsure_not_a_guess() -> None:
    r = VLMReaders(LLMClient(ImageBackend(LLMUnavailable("rate limited")), use_cache=False))
    assert r.polarity(_crop(), "diode") == ("unsure", 0.0)
    assert r.switch(_crop()) == ("unsure", 0.0)
    assert r.value(_crop()) == ValueReading("", 0.0, False)


def test_image_hash_is_part_of_cache_key(tmp_path, monkeypatch) -> None:
    import app.llm.client as client_mod

    monkeypatch.setattr(client_mod, "CACHE_DIR", tmp_path)
    be = ImageBackend({"state": "closed", "confidence": 0.95})
    r = VLMReaders(LLMClient(be))
    a, b = _crop(), _crop()
    b[:, :10] = 0
    r.switch(a)
    r.switch(a)  # cached
    r.switch(b)  # different crop -> new call
    assert len(be.images) == 2


def test_assign_labels_hungarian() -> None:
    r1 = Component(id="R1", kind="resistor", bbox=(100, 100, 200, 130))
    r2 = Component(id="R2", kind="resistor", bbox=(260, 100, 360, 130))
    d1 = Component(id="D1", kind="led", bbox=(400, 100, 440, 140))  # LEDs carry no value
    t_mid = (205, 80, 255, 98)  # between R1 and R2, slightly nearer R1
    t_r1 = (120, 70, 170, 95)
    t_far = (600, 500, 650, 520)
    got = assign_labels([r1, r2, d1], [t_mid, t_r1, t_far])
    assert got == {"R1": t_r1, "R2": t_mid}


@pytest.mark.parametrize(
    "kind,reading,expected",
    [
        ("resistor", ValueReading("4k7", 0.9, True), (4700.0, False)),
        ("battery", ValueReading("9V", 0.95, True), (9.0, False)),
        ("resistor", ValueReading("9V", 0.95, True), (None, True)),  # unit clash -> ask
        ("resistor", ValueReading("4k7", 0.4, True), (None, True)),  # low confidence -> ask
        ("resistor", ValueReading("", 0.9, False), (None, True)),
        ("resistor", ValueReading("4kk7?", 0.9, True), (None, True)),
    ],
)
def test_decide_value(kind, reading, expected) -> None:
    d = decide_value(kind, reading, 0.7)
    assert (d.value_si, d.unreadable) == expected


def test_perceiver_reads_values_and_asks_when_unreadable() -> None:
    pp, dets = led_loop("right")
    seen: list[np.ndarray] = []

    def good_reader(crop: np.ndarray) -> ValueReading:
        seen.append(crop)
        return ValueReading("220", 0.92, True)

    out = PipelinePerceiver(detector=FakeDetector(dets), value_reader=good_reader).perceive(pp)
    r1 = next(c for c in out.components if c.id == "R1")
    assert r1.value_si == 220.0 and r1.value_text == "220" and len(seen) == 1
    assert out.versions["values"] == "vlm-v1"

    out = PipelinePerceiver(
        detector=FakeDetector(dets), value_reader=lambda c: ValueReading("2?0", 0.3, True)
    ).perceive(pp)
    amb = [a for a in out.ambiguities if a.kind == "value_unreadable"]
    assert [a.component for a in amb] == ["R1"] and amb[0].options == []
    assert "couldn't read" in amb[0].question

    out = PipelinePerceiver(detector=FakeDetector(dets)).perceive(pp)  # no VLM at all
    assert not [a for a in out.ambiguities if a.kind == "value_unreadable"]
    assert any("numeric checks skipped" in i for i in out.issues)

    out = PipelinePerceiver(detector=FakeDetector(dets), ask_values=True).perceive(pp)
    assert [a.component for a in out.ambiguities if a.kind == "value_unreadable"] == ["R1"]


def test_png_bytes_grayscale_and_rgb() -> None:
    assert png_bytes(np.zeros((5, 5), np.uint8)).startswith(b"\x89PNG")
    assert png_bytes(np.zeros((5, 5, 3), np.uint8)).startswith(b"\x89PNG")
