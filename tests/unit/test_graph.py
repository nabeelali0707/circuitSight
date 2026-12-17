"""Graph routing tests with stubbed perception (docs/14: retake, abstain, interrupt/resume)."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from app.graph.checkpoint import checkpoint_serde
from app.graph.graph import build_analysis_graph, to_result
from app.graph.perceiver import PerceptionOutput
from app.perception.netlist import PerceptionError
from app.schemas import Ambiguity, make_two_terminal
from app.storage import ArtifactStore
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from PIL import Image

from tests.sim.golden_decks import deck


@pytest.fixture(autouse=True)
def _mna(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NGSPICE_BIN", "no-ngspice-here")


def _photo(blur: bool = False) -> bytes:
    img = np.full((900, 1200, 3), 60, np.uint8)
    cv2.fillPoly(
        img,
        [np.array([[150, 80], [1050, 120], [1020, 840], [170, 800]], np.int32)],
        (235, 235, 230),
    )
    cv2.rectangle(img, (350, 300), (850, 600), (30, 30, 30), 4)
    if blur:
        img = cv2.GaussianBlur(img, (51, 51), 20)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def led_circuit(reversed_led: bool) -> PerceptionOutput:
    """V1 -> R1 -> D1 -> back, as a perceiver would emit it."""
    v1 = make_two_terminal("V1", "battery", 9.0)
    r1 = make_two_terminal("R1", "resistor", 470.0)
    d1 = make_two_terminal("D1", "led")
    for c, pts in (
        (v1, [(0, 0), (0, 100)]),
        (r1, [(50, 0), (150, 0)]),
        (d1, [(200, 0), (200, 100)]),
    ):
        for t, p in zip(c.terminals, pts, strict=True):
            t.xy = p
    a, k = ("D1.cathode", "D1.anode") if reversed_led else ("D1.anode", "D1.cathode")
    groups = [{"V1.pos", "R1.a"}, {"R1.b", a}, {k, "V1.neg"}]
    return PerceptionOutput([v1, r1, d1], groups)


class StubPerceiver:
    def __init__(self, out: PerceptionOutput | None = None, fail: bool = False) -> None:
        self.out, self.fail = out, fail

    def perceive(self, pp):  # noqa: ANN001
        if self.fail:
            raise PerceptionError("no detector")
        assert self.out is not None
        return self.out


def _run(tmp_path, perceiver, image: bytes | None = None, **inputs):
    store = ArtifactStore(tmp_path)
    graph = build_analysis_graph(
        InMemorySaver(serde=checkpoint_serde()), perceiver=perceiver, store=store
    )
    sid = "sub_test1"
    if image is not None:
        inputs["image_uri"] = store.save(sid, "original.jpg", image)
    cfg = {"configurable": {"thread_id": sid}}
    out = graph.invoke({"submission_id": sid, **inputs}, cfg)
    return graph, cfg, out


def test_reversed_led_end_to_end(tmp_path) -> None:
    _, _, out = _run(tmp_path, StubPerceiver(led_circuit(True)), _photo(), claims_raw=["LED is on"])
    res = to_result(out)
    assert res.status == "complete"
    ids = {v.check_id for v in res.violations}
    assert {"C04_LED_REVERSED", "K03_CLAIM_STATE", "C02_NO_GROUND_SYMBOL"} == ids
    assert {m.violation_id for m in res.messages} == {v.id for v in res.violations}
    assert res.versions["sim_engine"] == "mna" and res.versions["verbalizer"] == "template"
    assert "simulate" in res.timings_ms
    assert (tmp_path / "sub_test1" / "deck.cir").exists()


def test_blurry_photo_needs_retake(tmp_path) -> None:
    _, _, out = _run(tmp_path, StubPerceiver(led_circuit(False)), _photo(blur=True))
    res = to_result(out)
    assert res.status == "needs_retake" and res.abstain_reason


def test_perception_failure_abstains(tmp_path) -> None:
    _, _, out = _run(tmp_path, StubPerceiver(fail=True), _photo())
    res = to_result(out)
    assert res.status == "abstained" and "couldn't read" in (res.abstain_reason or "")
    assert res.violations == []  # never blame the student


def test_polarity_hitl_interrupt_and_resume(tmp_path, caplog) -> None:
    po = led_circuit(True)
    po.ambiguities = [
        Ambiguity(
            id="A1",
            kind="polarity",
            region=(190, 0, 210, 100),
            question="Which way does D1 point?",
            options=["as_detected", "reversed"],
            impact=1.0,
            component="D1",
        )
    ]
    graph, cfg, out = _run(tmp_path, StubPerceiver(po), _photo())
    assert "__interrupt__" in out
    q = out["__interrupt__"][0].value
    assert q["type"] == "confirmation_required" and q["questions"][0]["id"] == "A1"
    assert to_result(out, out["__interrupt__"]).status == "needs_confirmation"

    final = graph.invoke(Command(resume={"A1": "reversed"}), cfg)
    res = to_result(final)
    assert res.status == "complete"
    assert "C04_LED_REVERSED" not in {v.check_id for v in res.violations}  # student fixed it
    # resuming reads the checkpoint back: every type in it must be on the allowlist
    assert "unregistered type" not in caplog.text
    assert "Blocked deserialization" not in caplog.text


def test_too_much_ambiguity_abstains(tmp_path) -> None:
    po = led_circuit(False)
    po.ambiguities = [
        Ambiguity(
            id=f"A{i}",
            kind="polarity",
            region=(0, 0, 1, 1),
            question="?",
            options=["as_detected", "reversed"],
            impact=1.0,
            component="D1",
        )
        for i in range(3)
    ]
    _, _, out = _run(tmp_path, StubPerceiver(po), _photo())
    assert to_result(out).status == "abstained"


def test_junction_merge_from_confirmation(tmp_path) -> None:
    po = led_circuit(False)
    # perceiver unsure whether R1.b joins the LED anode
    po.wire_groups = [{"V1.pos", "R1.a"}, {"R1.b"}, {"D1.anode"}, {"D1.cathode", "V1.neg"}]
    po.ambiguities = [
        Ambiguity(
            id="J1",
            kind="junction_vs_crossover",
            region=(0, 0, 1, 1),
            question="Do these wires connect?",
            options=["connected", "crossover"],
            impact=0.8,
            merges={"connected": [["R1.b", "D1.anode"]]},
        )
    ]
    graph, cfg, out = _run(tmp_path, StubPerceiver(po), _photo())
    final = graph.invoke(Command(resume={"J1": "connected"}), cfg)
    res = to_result(final)
    assert res.status == "complete"
    assert res.sim and res.sim.branch_i["D1"] > 0.01


def test_netlist_mode_skips_perception(tmp_path) -> None:
    _, _, out = _run(
        tmp_path,
        StubPerceiver(fail=True),
        None,
        netlist_input=deck("divider"),
        claims_raw=["V(R2)=4V"],
    )
    res = to_result(out)
    assert res.status == "complete"
    assert [v.check_id for v in res.violations] == ["K01_CLAIM_VOLTAGE"]


def _value_question(po: PerceptionOutput) -> PerceptionOutput:
    po.components = [
        c.model_copy(update={"value_si": None}) if c.id == "R1" else c for c in po.components
    ]
    po.ambiguities = [
        Ambiguity(
            id="value:R1",
            kind="value_unreadable",
            region=(50, -30, 150, -5),
            question="I couldn't read the value next to R1. What does it say?",
            options=[],
            impact=0.5,
            component="R1",
        )
    ]
    return po


def test_value_answer_is_parsed_and_used(tmp_path) -> None:
    graph, cfg, out = _run(tmp_path, StubPerceiver(_value_question(led_circuit(False))), _photo())
    assert out["__interrupt__"][0].value["questions"][0]["id"] == "value:R1"
    final = graph.invoke(Command(resume={"value:R1": "4k7"}), cfg)
    res = to_result(final)
    assert res.status == "complete" and res.netlist is not None
    assert res.netlist.component("R1").value_si == 4700.0


def test_values_never_cause_abstention_and_may_stay_empty(tmp_path) -> None:
    po = _value_question(led_circuit(False))
    po.ambiguities = [
        po.ambiguities[0].model_copy(update={"id": f"value:{i}", "component": "R1"})
        for i in range(8)  # 8 x 0.5 would be over hitl_max if values counted as risk
    ]
    graph, cfg, out = _run(tmp_path, StubPerceiver(po), _photo())
    assert len(out["__interrupt__"][0].value["questions"]) == 8
    res = to_result(graph.invoke(Command(resume={"value:0": ""}), cfg))
    assert res.status == "complete" and res.sim is not None
    assert res.sim.placeholder_values == ["R1"]


def test_switch_answer_sets_kind(tmp_path) -> None:
    po = led_circuit(False)
    po.ambiguities = [
        Ambiguity(
            id="switch:R1",
            kind="component_class",
            region=(50, 0, 150, 10),
            question="I couldn't tell if switch R1 is drawn open or closed. Which is it?",
            options=["switch_open", "switch_closed"],
            impact=0.5,
            component="R1",
        )
    ]
    graph, cfg, _ = _run(tmp_path, StubPerceiver(po), _photo())
    res = to_result(graph.invoke(Command(resume={"switch:R1": "switch_open"}), cfg))
    assert res.status == "complete" and res.netlist is not None
    assert res.netlist.component("R1").kind == "switch_open"


def test_led_diode_answer_sets_kind(tmp_path) -> None:
    po = led_circuit(False)
    po.ambiguities = [
        Ambiguity(
            id="class:D1",
            kind="component_class",
            region=(190, 0, 210, 100),
            question="I couldn't tell if D1 is drawn as an LED or a plain diode. Which is it?",
            options=["led", "diode"],
            impact=0.8,
            component="D1",
        )
    ]
    graph, cfg, out = _run(tmp_path, StubPerceiver(po), _photo())
    assert out["__interrupt__"][0].value["questions"][0]["id"] == "class:D1"
    res = to_result(graph.invoke(Command(resume={"class:D1": "diode"}), cfg))
    assert res.status == "complete" and res.netlist is not None
    assert res.netlist.component("D1").kind == "diode"
