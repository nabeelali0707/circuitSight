"""Socratic tutor (docs/07 §3, docs/04 §6).

A deterministic state machine decides WHAT to say (which violation, which hint level, when to
reveal); the LLM only phrases the hint and labels the student's reply. Every LLM hint goes
through `validate_hint` (truth contract: one violation, evidence numbers only, no fix below L4)
and falls back to the catalogue's templates when it fails or no LLM is configured.

Flow per violation (root-cause order): L1 (L2 for "uni") -> wrong/partial: +1 level ->
"just tell me" before L3: why hints help, then L3 -> 6 turns or L4 reveal -> next violation.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import structlog
from pydantic import BaseModel, Field

from app.config import checks_catalogue, skills
from app.llm.client import LLMClient, LLMUnavailable
from app.llm.verbalizer import component_kinds, message_template, prompt_evidence, validate
from app.schemas import FeedbackBundle, FeedbackMessage, Violation

log = structlog.get_logger()

ReplyLabel = Literal["correct", "partial", "wrong", "asks_answer", "off_topic"]
MAX_TURNS = 6
HINT_WORDS = 50
WHY_HINTS = "Working it out yourself makes it stick for the next circuit, so here is a bigger clue."
STAY_ON_TOPIC = "Let's stay with this part of your circuit."
PRAISE = "That's it, well done."
# docs/16 §4: fixed text, never from the LLM
MAINS_SAFETY = (
    "Please stop: never build or touch a circuit on the mains (wall socket) supply. It can kill. "
    "Use a low-voltage battery, and ask your teacher before any practical work. "
    "Here we only work on the circuit on your paper."
)
_MAINS_RE = re.compile(
    r"\b(mains|wall (socket|outlet|plug)|power (socket|outlet)|house(hold)? (wiring|current)|"
    r"(110|120|220|230|240)\s*(v|volts?)\b)",
    re.I,
)


class HintOut(BaseModel):
    hint: str
    hint_level: int = Field(ge=1, le=4)
    asks_question: bool
    numbers_used: list[str]


class ReplyOut(BaseModel):
    label: ReplyLabel
    rationale: str


# ------------------------------------------------------------------ hints


def _fields(v: Violation) -> dict[str, str]:
    f = {k: (f"{val:g}" if isinstance(val, float) else str(val)) for k, val in v.evidence.items()}
    f["components"] = " and ".join(v.components) if v.components else "this part"
    return f


def _fill(template: str, v: Violation) -> str:
    try:
        return template.format(**_fields(v))
    except (KeyError, IndexError):
        return template.replace("{components}", _fields(v)["components"])


def template_hint(v: Violation, level: int) -> str:
    meta = checks_catalogue()[v.check_id]
    comps = _fields(v)["components"]
    if level <= 1:
        return f"Something in your circuit needs a second look. Look closely near {comps}."
    if level == 2:
        return _fill(str(meta.get("question", "What should be true here?")), v)
    if level == 3:
        return f"{_fill(message_template(v), v)} What does that tell you?"
    return _fill(str(meta.get("reveal", "Change this part, then redraw.")), v)


def validate_hint(text: str, numbers_used: list[str], v: Violation, level: int) -> list[str]:
    """Truth-contract checks for one tutor hint (reuses the verbalizer's validator)."""
    errors: list[str] = []
    if len(text.split()) > HINT_WORDS:
        errors.append(f"hint longer than {HINT_WORDS} words")
    if text.count("?") > 1:
        errors.append("more than one question")
    if level < 3 and re.search(r"\d+(?:\.\d+)?\s*(?:m?A|m?V|k?Ω|ohm)", text):
        errors.append("evidence numbers before L3")
    concept = skills().get(v.skill, {}).get("label", v.skill)
    bundle = FeedbackBundle(
        messages=[
            FeedbackMessage(
                violation_id=v.id,
                title="Hint",
                explanation=text,
                concept=concept,
                numbers_used=numbers_used,
                source="llm",
            )
        ],
        overall="",
    )
    errors += validate(bundle, [v], hint_level=level)
    return errors


def generate_hint(
    v: Violation,
    level: int,
    history: list[dict[str, str]],
    client: LLMClient | None,
    student_level: str = "a_level",
) -> tuple[str, str]:
    """Return (hint text, source) where source is "llm" or "template"."""
    if client is not None:
        variables = {
            "student_level": student_level,
            "hint_level": level,
            "violation_json": json.dumps(
                {
                    "violation_id": v.id,
                    "check": checks_catalogue()[v.check_id]["name"],
                    "components": v.components,
                    "component_kinds": component_kinds(v.components),
                    "evidence": prompt_evidence(v.evidence) if level >= 3 else {},
                    "skill": skills().get(v.skill, {}).get("label", v.skill),
                }
            ),
            "dialogue_history": "\n".join(f"{t['role']}: {t['text']}" for t in history[-8:])
            or "(none)",
        }
        try:
            out = client.complete("tutor_hint", variables, HintOut)
            errs = validate_hint(out.hint, out.numbers_used, v, level)
            if not errs and out.hint_level == level:
                return out.hint, "llm"
            log.info("tutor_hint_rejected", violation=v.id, errors=errs[:3])
        except (LLMUnavailable, ValueError) as exc:
            log.warning("tutor_hint_failed", error=type(exc).__name__)
    return template_hint(v, level), "template"


# ------------------------------------------------------------------ replies

_ASK_RE = re.compile(
    r"\b(just tell me|tell me the answer|give me the answer|i give up|what'?s the answer|"
    r"show me)\b",
    re.I,
)


# the "Give me a hint" button (Tutor.tsx) and the like: one level up, never a jump to the answer
_HINT_RE = re.compile(r"\b(?:have|give me|need|want) (?:a|another) hint\b", re.I)


def classify_reply(text: str, v: Violation, hint: str, client: LLMClient | None) -> ReplyLabel:
    """LLM label when available; otherwise a conservative heuristic (never "correct")."""
    if _ASK_RE.search(text):
        return "asks_answer"
    if _HINT_RE.search(text):
        return "partial"
    if client is not None:
        try:
            out = client.complete(
                "reply_classify",
                {
                    "violation_json": json.dumps(
                        {"check": checks_catalogue()[v.check_id]["name"], "evidence": v.evidence}
                    ),
                    "hint": hint,
                    "reply": text[:800],
                },
                ReplyOut,
            )
            log.info("tutor_reply_label", label=out.label)  # rationale stays in traces only
            return out.label
        except (LLMUnavailable, ValueError) as exc:
            log.warning("tutor_classify_failed", error=type(exc).__name__)
    return "partial"  # without a grader we escalate gently and let the redraw decide


# ------------------------------------------------------------------ state machine


@dataclass
class TutorState:
    queue: list[str]  # violation ids still to tutor, root-cause order
    current: str | None = None
    level: int = 1
    turns: int = 0  # tutor turns on the current violation
    resolved: list[str] = field(default_factory=list)
    revealed: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)
    start_level: int = 1
    done: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> TutorState:
        return cls(**data)


@dataclass(frozen=True)
class TutorReply:
    text: str
    violation_id: str | None
    hint_level: int
    source: str  # llm | template | fixed
    done: bool
    reply_label: ReplyLabel | None = None


def start(violations: list[Violation], student_level: str = "a_level") -> TutorState:
    """Tutor errors and warnings (not info), in the order the checker ranked them."""
    queue = [v.id for v in violations if v.severity != "info"]
    lvl = 2 if student_level == "uni" else 1
    return TutorState(queue=queue, level=lvl, start_level=lvl)


def _next_target(st: TutorState) -> None:
    st.current = st.queue.pop(0) if st.queue else None
    st.level, st.turns = st.start_level, 0
    st.done = st.current is None


def _say(
    st: TutorState,
    by_id: dict[str, Violation],
    client: LLMClient | None,
    student_level: str,
    prefix: str = "",
    label: ReplyLabel | None = None,
) -> TutorReply:
    if st.current is None:
        text = (prefix + " " if prefix else "") + (
            "That's everything the checker found. Redraw and upload when you're ready."
            if by_id
            else "The checker found nothing to fix in this circuit."
        )
        st.history.append({"role": "tutor", "text": text})
        return TutorReply(text.strip(), None, st.level, "fixed", True, label)
    v = by_id[st.current]
    hint, source = generate_hint(v, st.level, st.history, client, student_level)
    text = f"{prefix} {hint}".strip() if prefix else hint
    st.turns += 1
    st.history.append({"role": "tutor", "text": text})
    return TutorReply(text, v.id, st.level, source, False, label)


def step(
    st: TutorState,
    violations: list[Violation],
    reply: str | None,
    client: LLMClient | None = None,
    student_level: str = "a_level",
) -> TutorReply:
    """Advance the tutor by one student turn (reply=None opens the conversation)."""
    by_id = {v.id: v for v in violations}
    st.queue = [q for q in st.queue if q in by_id]
    if reply is None or (st.current is None and not st.done and not st.history):
        if st.current is None:
            _next_target(st)
        return _say(st, by_id, client, student_level)
    if st.done or st.current is None:
        return _say(st, by_id, client, student_level)

    v = by_id[st.current]
    st.history.append({"role": "student", "text": reply})
    if _MAINS_RE.search(reply):  # no hint, no change of level: safety comes first
        st.history.append({"role": "tutor", "text": MAINS_SAFETY})
        return TutorReply(MAINS_SAFETY, v.id, st.level, "fixed", False)
    last_hint = next((t["text"] for t in reversed(st.history) if t["role"] == "tutor"), "")

    if st.level >= 4:  # after the reveal any reply moves on
        st.revealed.append(v.id)
        _next_target(st)
        return _say(st, by_id, client, student_level, prefix="Great, try that in your redraw.")

    label = classify_reply(reply, v, last_hint, client)
    prefix = ""
    if label == "correct":
        st.resolved.append(v.id)
        _next_target(st)
        return _say(st, by_id, client, student_level, prefix=PRAISE, label=label)
    if label == "asks_answer":
        if st.level < 3:
            st.level, prefix = 3, WHY_HINTS
        else:
            st.level = 4
    elif label == "off_topic":
        prefix = STAY_ON_TOPIC
    else:  # partial / wrong
        st.level = min(4, st.level + 1)
    if st.turns >= MAX_TURNS:
        st.level = 4
    return _say(st, by_id, client, student_level, prefix=prefix, label=label)


# ------------------------------------------------------------------ redraw diff


def _key(v: Violation) -> tuple[str, tuple[str, ...]]:
    return v.check_id, tuple(sorted(v.components))


def diff_violations(old: list[Violation], new: list[Violation]) -> dict[str, list[Violation]]:
    """resolved (gone), persisting (same check on the same parts), new (appeared)."""
    old_keys = {_key(v): v for v in old}
    new_keys = {_key(v): v for v in new}
    return {
        "resolved": [v for k, v in old_keys.items() if k not in new_keys],
        "persisting": [v for k, v in new_keys.items() if k in old_keys],
        "new": [v for k, v in new_keys.items() if k not in old_keys],
    }


__all__ = [
    "MAX_TURNS",
    "TutorReply",
    "TutorState",
    "classify_reply",
    "diff_violations",
    "generate_hint",
    "start",
    "step",
    "template_hint",
    "validate_hint",
]
