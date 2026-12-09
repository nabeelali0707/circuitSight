"""Second look at LED/diode proposals (ADR-0013): policy, crops, perceiver wiring, answers."""

from __future__ import annotations

import numpy as np
import pytest
from app.graph.nodes.analysis import _apply_confirmations
from app.graph.perceiver import (
    PipelinePerceiver,
    apply_second_look,
    second_look_ambiguities,
)
from app.perception.detect import Detection
from app.perception.second_look import SecondLook, SecondLookDecision, decide, square_crop
from app.schemas import Ambiguity, make_two_terminal

KW = {"accept_score": 0.45, "band": 0.15, "none_threshold": 0.5}


def test_decide_accepts_only_when_detector_and_classifier_are_both_confident() -> None:
    assert decide((0.05, 0.9, 0.05), 0.8, **KW).call == "led"
    assert decide((0.9, 0.05, 0.05), 0.8, **KW).call == "diode"
    # detector unsure (below accept score): ask, even if the classifier is sure
    assert decide((0.05, 0.9, 0.05), 0.3, **KW).call == "ask"
    # classifier unsure (0.6 is inside the 0.5 + 0.15 band): ask
    assert decide((0.35, 0.6, 0.05), 0.8, **KW).call == "ask"


def test_decide_drops_non_symbols_first() -> None:
    assert decide((0.2, 0.2, 0.6), 0.9, **KW).call == "drop"
    assert decide((0.2, 0.3, 0.5), 0.9, **KW).call == "drop"  # none_threshold is inclusive


def test_square_crop_is_square_and_pads_with_white_outside_the_image() -> None:
    rgb = np.zeros((100, 200, 3), np.uint8)
    out = square_crop(rgb, (0.0, 0.0, 40.0, 20.0), 0.25, 96)
    assert out.shape == (96, 96, 3)
    assert out[0, 0].tolist() == [255, 255, 255]  # outside the page -> white
    assert out[48, 48].tolist() == [0, 0, 0]  # the box centre is inside the page
    assert square_crop(rgb, (500.0, 500.0, 520.0, 520.0), 0.25, 96).min() == 255  # fully outside


class FakeSession:
    """Returns fixed logits per crop, in the classifier's (diode, led, none) order."""

    def __init__(self, logits: list[list[float]]) -> None:
        self.logits = np.array(logits, dtype=np.float32)

    def get_inputs(self):  # noqa: ANN201
        class _I:
            name = "x"

        return [_I()]

    def run(self, _o, feed):  # noqa: ANN001, ANN201
        assert feed["x"].shape == (len(self.logits), 3, 96, 96)
        return [self.logits]


def _sl(logits: list[list[float]]) -> SecondLook:
    return SecondLook(FakeSession(logits), ["diode", "led", "none"], 96, 0.25, "test")


def _page() -> np.ndarray:
    return np.full((200, 400, 3), 255, np.uint8)


def test_class_order_is_checked() -> None:
    with pytest.raises(ValueError, match="classes"):
        SecondLook(FakeSession([]), ["led", "diode", "none"], 96, 0.25, "x")


def test_apply_second_look_accepts_asks_and_drops() -> None:
    dets = [
        Detection("diode", 0.9, (10, 10, 50, 40), ("led", 0.2)),  # classifier says LED, sure
        Detection("led", 0.2, (100, 10, 140, 40), None),  # low detector score -> ask
        Detection("led", 0.8, (200, 10, 240, 40), None),  # classifier says none -> drop
        Detection("resistor", 0.9, (300, 10, 340, 40), None),  # not looked at
    ]
    sl = _sl([[0.0, 5.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])  # 3 LED/diode boxes only
    out, ask = apply_second_look(dets, _page(), sl)
    assert [d.cls for d in out] == ["led", "led", "resistor"]
    assert out[0].alt is None  # a confident call must not raise a tie question later
    assert ask == {(100, 10, 140, 40)}


def test_ask_guess_follows_the_classifier_and_keeps_the_detector_runner_up() -> None:
    dets = [Detection("led", 0.3, (10, 10, 50, 40), ("diode", 0.25))]
    out, ask = apply_second_look(dets, _page(), _sl([[1.0, 0.5, 0.0]]))  # leans diode
    assert out[0].cls == "diode" and out[0].alt == ("diode", 0.25) and ask


def test_second_look_question_offers_led_diode_or_neither() -> None:
    c = make_two_terminal("D1", "led")
    c.bbox = (1.0, 2.0, 3.0, 4.0)
    ambs = second_look_ambiguities([c], {c.bbox})
    assert len(ambs) == 1 and ambs[0].id == "class:D1"
    assert ambs[0].options == ["led", "diode", "none"]
    assert "you" not in ambs[0].question.lower()  # blame the ink, not the student
    assert "couldn't read" in ambs[0].question
    assert second_look_ambiguities([c], set()) == []


def test_answer_none_removes_the_component_and_its_wire_terminals() -> None:
    from types import SimpleNamespace

    d1, r1 = make_two_terminal("D1", "led"), make_two_terminal("R1", "resistor")
    amb = Ambiguity(
        id="class:D1",
        kind="component_class",
        region=(0, 0, 1, 1),
        question="q",
        options=["led", "diode", "none"],
        impact=0.8,
        component="D1",
    )
    state = SimpleNamespace(
        wire_groups=[["D1.anode", "R1.a"], ["D1.cathode"], ["R1.b"]],
        components=[d1, r1],
        ambiguities=[amb],
        confirmations={"class:D1": "none"},
        netlist_input=None,
        nets=[],
    )
    comps, groups = _apply_confirmations(state)  # type: ignore[arg-type]
    assert [c.id for c in comps] == ["R1"]
    assert {frozenset(g) for g in groups} == {frozenset({"R1.a"}), frozenset({"R1.b"})}


def test_perceiver_without_the_model_file_behaves_as_before(monkeypatch) -> None:
    monkeypatch.setattr(SecondLook, "load", classmethod(lambda cls, path=None: None))
    p = PipelinePerceiver(detector=object())  # type: ignore[arg-type]
    assert p._get_second_look() is None


def test_decision_is_a_plain_value() -> None:
    assert SecondLookDecision("ask", 0.1, 0.2, 0.3).call == "ask"
