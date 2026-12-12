"""Adversarial tests for the truth-contract validator (docs/14: 100% of rules covered)."""

import json
from typing import Any

import pytest
from app.llm.client import LLMClient, strict_schema
from app.llm.verbalizer import (
    _LLMBundle,
    extract_numbers,
    template_bundle,
    validate,
    verbalize,
)
from app.schemas import FeedbackBundle, FeedbackMessage, Violation
from app.sim import run_checks, simulate

from tests.sim.golden_decks import GOLDEN, deck

C04 = Violation(
    id="V-001",
    check_id="C04_LED_REVERSED",
    severity="error",
    skill="diode_polarity",
    components=["D1"],
    nets=["N2", "N3"],
    source="simulation",
    evidence={
        "I_D_as_drawn_mA": 0.0,
        "V_AK_as_drawn_V": -6.1,
        "I_D_if_flipped_mA": 14.9,
        "led_ion_mA": 1.0,
        "anode_net": "N3",
        "cathode_net": "N2",
    },
)
INFO = Violation(
    id="V-002",
    check_id="C02_NO_GROUND_SYMBOL",
    severity="info",
    skill="grounding",
    components=["V1"],
    source="structural",
    evidence={"reference_net": "N0"},
)


def msg(**kw: Any) -> FeedbackMessage:
    base = dict(
        violation_id="V-001",
        title="No current through D1",
        explanation="As drawn, D1 carries 0 mA. If it pointed the other way, 14.9 mA would flow.",
        concept="diode_polarity",
        numbers_used=["0 mA", "14.9 mA"],
    )
    base.update(kw)
    return FeedbackMessage(**base)


def bundle(*msgs: FeedbackMessage, overall: str = "One issue with D1.") -> FeedbackBundle:
    return FeedbackBundle(messages=list(msgs), overall=overall)


def test_valid_bundle_passes() -> None:
    assert validate(bundle(msg()), [C04]) == []


def test_concept_label_accepted() -> None:
    assert validate(bundle(msg(concept="Diode/LED direction")), [C04]) == []


def test_invented_violation_id() -> None:
    errs = validate(bundle(msg(), msg(violation_id="V-999")), [C04])
    assert any("unknown violation_id" in e for e in errs)


def test_duplicate_message() -> None:
    assert any("duplicate" in e for e in validate(bundle(msg(), msg()), [C04]))


def test_error_violation_must_be_covered() -> None:
    errs = validate(bundle(), [C04, INFO])
    assert errs == ["error violation V-001 not covered"]  # info may be left out


def test_extra_number_rejected() -> None:
    errs = validate(
        bundle(
            msg(
                explanation="D1 carries 0 mA; with a 470 resistor it is fine.",
                numbers_used=["0", "470"],
            )
        ),
        [C04],
    )
    assert any("'470'" in e and "not in evidence" in e for e in errs)


def test_unit_converted_number_accepted() -> None:
    m = msg(explanation="Flipped, about 0.0149 A would flow through D1.", numbers_used=["0.0149 A"])
    assert validate(bundle(m), [C04]) == []


def test_wrong_unit_conversion_rejected() -> None:
    m = msg(explanation="Flipped, 14.9 A would flow through D1.", numbers_used=["14.9 A"])
    assert any("not in evidence" in e for e in validate(bundle(m), [C04]))


def test_rounding_beyond_tolerance_rejected() -> None:
    m = msg(explanation="Flipped, 15 mA would flow through D1.", numbers_used=["15 mA"])
    assert any("not in evidence" in e for e in validate(bundle(m), [C04]))


def test_number_missing_from_numbers_used() -> None:
    m = msg(numbers_used=["14.9 mA"])
    assert any("missing from numbers_used" in e for e in validate(bundle(m), [C04]))


def test_negative_voltage_magnitude() -> None:
    m = msg(explanation="D1's anode is 6.1 V below its cathode.", numbers_used=["6.1 V"])
    assert validate(bundle(m), [C04]) == []


def test_foreign_component_rejected() -> None:
    m = msg(explanation="R1 limits current, but D1 carries 0 mA.", numbers_used=["0"])
    assert any("component R1" in e for e in validate(bundle(m), [C04]))


@pytest.mark.parametrize(
    "phrase",
    [
        "You should flip D1.",
        "Rotate the LED.",
        "Reverse D1 and try again.",
        "Turn it around.",
        "It should be connected to the other side.",
    ],
)
def test_solution_leak_below_l4(phrase: str) -> None:
    m = msg(explanation=phrase, numbers_used=[])
    assert any("reveals the fix" in e for e in validate(bundle(m), [C04], hint_level=1))
    assert not any("reveals the fix" in e for e in validate(bundle(m), [C04], hint_level=4))


def test_unkind_word_rejected() -> None:
    m = msg(explanation="This is obviously backwards.", numbers_used=[])
    assert any("banned word" in e for e in validate(bundle(m), [C04], hint_level=4))


def test_word_limits_and_concept() -> None:
    m = msg(
        title="one two three four five six seven eight nine",
        concept="ohms_law",
        explanation=" ".join(["word"] * 61),
        numbers_used=[],
    )
    errs = validate(bundle(m, overall=" ".join(["x"] * 31)), [C04])
    assert any("title" in e for e in errs)
    assert any("explanation longer" in e for e in errs)
    assert any("concept" in e for e in errs)
    assert any("overall longer" in e for e in errs)


def test_overall_cannot_add_issues() -> None:
    errs = validate(bundle(msg(), overall="Also R3 burns 5 W."), [C04])
    assert any("overall: number" in e for e in errs)
    assert any("overall: mentions component R3" in e for e in errs)


def test_component_ids_inside_words_are_not_numbers() -> None:
    nums = extract_numbers("R1 and LMP2 sit on N3; 4.7 kΩ and 20 mA")
    assert [n[3] for n in nums] == ["4.7 kΩ", "20 mA"]


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_templates_always_pass_validator(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NGSPICE_BIN", "no-ngspice-here")
    nl = deck(name)
    vs = run_checks(nl, simulate(nl))
    b = template_bundle(vs)
    assert validate(b, vs, hint_level=1) == [], name
    assert {m.violation_id for m in b.messages} == {v.id for v in vs}


# ------------------------------------------------------------------ verbalize() with fakes


class FakeBackend:
    name = "fake"
    model = "fake-1"

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = replies
        self.prompts: list[str] = []

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> str:
        self.prompts.append(prompt)
        return json.dumps(self.replies.pop(0))


GOOD = {"messages": [msg().model_dump(exclude={"source"})], "overall": "One issue with D1."}
BAD = {
    "messages": [
        msg(explanation="Flip D1, R1 is fine.", numbers_used=[]).model_dump(exclude={"source"})
    ],
    "overall": "x",
}


def test_verbalize_without_client_uses_templates() -> None:
    b, rep = verbalize([C04], client=None)
    assert rep["source"] == "template" and b.messages[0].source == "template"


def test_verbalize_accepts_valid_llm_output() -> None:
    client = LLMClient(FakeBackend([GOOD]), use_cache=False)
    b, rep = verbalize([C04], client=client)
    assert rep == {"source": "llm", "attempts": 1, "errors": []}
    assert b.messages[0].source == "llm"


def test_verbalize_regenerates_once_then_templates() -> None:
    be = FakeBackend([BAD, BAD])
    b, rep = verbalize([C04], client=LLMClient(be, use_cache=False), hint_level=1)
    assert rep["source"] == "template" and rep["attempts"] == 2
    assert "REJECTED BY THE VALIDATOR" in be.prompts[1]
    assert validate(b, [C04]) == []


def test_verbalize_recovers_on_second_attempt() -> None:
    b, rep = verbalize(
        [C04], client=LLMClient(FakeBackend([BAD, GOOD]), use_cache=False), hint_level=1
    )
    assert rep["source"] == "llm" and rep["attempts"] == 2


def test_strict_schema_shape() -> None:
    s = strict_schema(_LLMBundle)
    assert s["additionalProperties"] is False
    assert set(s["required"]) == {"messages", "overall"}


def test_response_cache(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.llm.client as cl

    monkeypatch.setattr(cl, "CACHE_DIR", tmp_path)
    be = FakeBackend([GOOD])
    client = LLMClient(be)
    verbalize([C04], client=client)
    verbalize([C04], client=client)  # second call served from cache
    assert client.calls == 1


def test_strict_schema_keeps_a_field_called_title() -> None:
    """Gemini answers 400 when a required field is missing from `properties` (2026-12-13)."""

    def check(node: object) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("properties"), dict):
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                check(v)

    s = strict_schema(_LLMBundle)
    check(s)
    assert "title" in s["$defs"]["_LLMMessage"]["properties"]
