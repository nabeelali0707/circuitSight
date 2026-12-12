"""Socratic tutor state machine and hint validation (docs/07 §3)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from app.config import checks_catalogue
from app.llm.client import LLMClient
from app.llm.tutor import (
    MAINS_SAFETY,
    MAX_TURNS,
    TutorState,
    classify_reply,
    diff_violations,
    generate_hint,
    start,
    step,
    template_hint,
    validate_hint,
)
from app.llm.verbalizer import extract_numbers
from app.schemas import Violation

C04 = Violation(
    id="V-001",
    check_id="C04_LED_REVERSED",
    severity="error",
    skill="diode_polarity",
    components=["D1"],
    evidence={"I_D_as_drawn_mA": 0.0, "I_D_if_flipped_mA": 15.2},
    source="simulation",
)
C05 = Violation(
    id="V-002",
    check_id="C05_NO_CURRENT_LIMIT",
    severity="error",
    skill="current_limiting",
    components=["D2"],
    evidence={"I_D_mA": 140.0, "led_imax_mA": 30.0},
    source="simulation",
)
C02 = Violation(
    id="V-003",
    check_id="C02_NO_GROUND_SYMBOL",
    severity="info",
    skill="grounding",
    components=["V1"],
    evidence={},
    source="structural",
)


class Scripted:
    name, model = "fake", "fake-1"

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete_json(self, prompt: str, schema: dict[str, Any], images=None) -> str:
        self.prompts.append(prompt)
        return json.dumps(self.replies.pop(0))


@pytest.mark.parametrize("check_id", sorted(checks_catalogue()))
@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_every_template_hint_passes_the_contract(check_id: str, level: int) -> None:
    meta = checks_catalogue()[check_id]
    # evidence with every placeholder the template needs
    import string

    keys = [f for _, f, _, _ in string.Formatter().parse(meta["template"]) if f]
    ev: dict[str, Any] = {k: 12.5 for k in keys if k != "components"}
    for k in ("target", "claimed_state", "simulated_state"):
        if k in ev:
            ev[k] = "N2" if k == "target" else "on"
    v = Violation(
        id="V-001",
        check_id=check_id,
        severity=meta["severity"],
        skill=meta["skill"],
        components=["D1" if check_id.startswith(("C04", "C05")) else "R1"],  # LED checks
        evidence=ev,
        source="claim" if meta["type"] == "claim" else meta["type"],
    )
    text = template_hint(v, level)
    nums = [n[3] for n in extract_numbers(text)]
    assert validate_hint(text, nums, v, level) == [], text


def test_l1_l2_hints_reveal_no_numbers_or_fix() -> None:
    assert validate_hint("D1 carries 15.2 mA here.", ["15.2 mA"], C04, 2)
    assert validate_hint("You should reverse D1.", [], C04, 3)
    assert validate_hint("Reverse D1, then redraw.", [], C04, 4) == []
    assert validate_hint("Look at D1? And D2?", [], C04, 1)  # one question max + foreign part


def test_escalation_without_llm() -> None:
    st = start([C04, C02])
    assert st.queue == ["V-001"]  # info-level notes are not tutored
    r = step(st, [C04, C02], None)
    assert r.violation_id == "V-001" and r.hint_level == 1 and "D1" in r.text
    r = step(st, [C04, C02], "is it the battery?")  # no grader -> partial -> +1
    assert r.hint_level == 2 and r.reply_label == "partial"
    r = step(st, [C04, C02], "just tell me")
    assert r.hint_level == 3 and r.text.startswith("Working it out yourself")
    assert "15.2" in r.text
    r = step(st, [C04, C02], "just tell me")
    assert r.hint_level == 4 and "Reverse D1" in r.text
    r = step(st, [C04, C02], "ok")
    assert r.done and st.revealed == ["V-001"]


def test_correct_reply_moves_to_next_violation_with_llm() -> None:
    be = Scripted(
        [
            {
                "hint": "Something stops current near D1. Can you spot it?",
                "hint_level": 1,
                "asks_question": True,
                "numbers_used": [],
            },
            {"label": "correct", "rationale": "names anode/cathode"},
            # LLM hint for C05 tries to sneak in a number at L1 -> template fallback
            {
                "hint": "D2 carries 140 mA, too much!",
                "hint_level": 1,
                "asks_question": False,
                "numbers_used": ["140 mA"],
            },
        ]
    )
    client = LLMClient(be, use_cache=False)
    st = start([C04, C05])
    r = step(st, [C04, C05], None, client)
    assert r.source == "llm" and r.violation_id == "V-001"
    r = step(st, [C04, C05], "the LED's anode is on the low side", client)
    assert r.reply_label == "correct" and r.violation_id == "V-002"
    assert r.text.startswith("That's it") and r.source == "template"
    assert "140" not in r.text
    assert st.resolved == ["V-001"]
    assert "<reply>" in be.prompts[1]  # student text is fenced as data


def test_turn_cap_forces_reveal() -> None:
    st = start([C04])
    step(st, [C04], None)
    r = None
    for _ in range(MAX_TURNS):
        r = step(st, [C04], "hmm, the colour?")
        if r.hint_level == 4:
            break
    assert r is not None and r.hint_level == 4


def test_state_round_trips_json() -> None:
    st = start([C04, C05], student_level="uni")
    step(st, [C04, C05], None)
    again = TutorState.from_json(json.loads(json.dumps(st.to_json())))
    assert again == st and again.level == 2


def test_redraw_diff() -> None:
    new_c05 = C05.model_copy(update={"id": "V-001"})
    d = diff_violations([C04, C05], [new_c05, C02])
    assert [v.check_id for v in d["resolved"]] == ["C04_LED_REVERSED"]
    assert [v.check_id for v in d["persisting"]] == ["C05_NO_CURRENT_LIMIT"]
    assert [v.check_id for v in d["new"]] == ["C02_NO_GROUND_SYMBOL"]


def test_mains_voltage_gets_the_fixed_safety_message() -> None:
    st = start([C05])
    step(st, [C05], None)
    level = st.level
    for text in ("can I plug it into the wall socket?", "I will use 230 V", "what about mains?"):
        out = step(st, [C05], text)
        assert out.text == MAINS_SAFETY and out.source == "fixed"
    assert st.level == level
    assert step(st, [C05], "the 9 V battery").text != MAINS_SAFETY


def test_hint_without_numbers_when_a_lamp_value_is_assumed() -> None:
    v = C05.model_copy(update={"check_id": "C04_LED_REVERSED", "evidence": {"assumed": "LMP1"}})
    hint = template_hint(v, 3)
    assert "{" not in hint and "blocks the current" in hint


def test_hint_may_not_call_a_lamp_an_led() -> None:
    """Seen with Gemini on 2026-12-13: 'the LED component labeled LMP1'."""
    v = Violation(
        id="V-001",
        check_id="K03_CLAIM_STATE",
        severity="error",
        skill="diode_polarity",
        components=["LMP1"],
        evidence={"claimed_state": "off", "simulated_state": "on", "assumed": "LMP1"},
        source="claim",
    )
    assert validate_hint("Look closely at the LED labeled LMP1.", [], v, 1)
    assert not validate_hint("Look closely at the lamp LMP1.", [], v, 1)
    led = v.model_copy(update={"components": ["D1"]})
    assert not validate_hint("Look closely at the LED D1.", [], led, 1)
    assert validate_hint("Look closely at the bulb near D1.", [], led, 1)


def test_hint_may_not_show_raw_field_names() -> None:
    text = "I_D_as_drawn_mA is 0.0 for D1. What does that tell you?"
    assert any("raw field name" in e for e in validate_hint(text, ["0.0"], C04, 3))


def test_solver_noise_is_zero_in_the_prompt() -> None:
    v = C04.model_copy(update={"evidence": {"I_D_as_drawn_mA": 1.5e-9, "I_D_if_flipped_mA": 15.2}})
    fake = Scripted(
        [
            {
                "hint": "D1 carries 0 mA.",
                "hint_level": 3,
                "asks_question": False,
                "numbers_used": ["0 mA"],
            }
        ]
    )
    assert generate_hint(v, 3, [], LLMClient(fake, use_cache=False)) == ("D1 carries 0 mA.", "llm")
    assert "1.5e-09" not in fake.prompts[0]


def test_hint_button_goes_up_one_level_without_the_llm() -> None:
    st = start([C04])
    step(st, [C04], None)
    r = step(st, [C04], "I'm not sure yet. Can I have a hint?")
    assert (r.hint_level, r.reply_label) == (2, "partial")
    fake = Scripted([])  # any call would fail
    assert (
        classify_reply("Can I have a hint?", C04, "", LLMClient(fake, use_cache=False)) == "partial"
    )
