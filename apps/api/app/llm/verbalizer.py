"""Constrained verbalizer + the deterministic truth-contract validator (docs/07 §2, ADR-0006).

The LLM may only DESCRIBE violations the checker produced. `validate()` rejects any output
that references an unknown violation, uses a number not in the evidence, names a component
not in the violation, or reveals the fix below hint level 4. On failure: regenerate once,
then fall back to the template messages in config/checks.yaml (always available).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from app.config import checks_catalogue, load_yaml, skills
from app.llm.client import LLMClient, LLMUnavailable
from app.schemas import FeedbackBundle, FeedbackMessage, Violation

# ------------------------------------------------------------------ LLM-facing schemas


class _LLMMessage(BaseModel):
    violation_id: str
    title: str
    explanation: str
    concept: str
    numbers_used: list[str]


class _LLMBundle(BaseModel):
    messages: list[_LLMMessage]
    overall: str


# ------------------------------------------------------------------ number handling

_UNIT_MULT: dict[str, tuple[float, str]] = {
    "ua": (1e-6, "A"),
    "µa": (1e-6, "A"),
    "ma": (1e-3, "A"),
    "a": (1.0, "A"),
    "amp": (1.0, "A"),
    "amps": (1.0, "A"),
    "mv": (1e-3, "V"),
    "v": (1.0, "V"),
    "kv": (1e3, "V"),
    "volt": (1.0, "V"),
    "volts": (1.0, "V"),
    "ω": (1.0, "ohm"),
    "ohm": (1.0, "ohm"),
    "ohms": (1.0, "ohm"),
    "kω": (1e3, "ohm"),
    "k": (1e3, "ohm"),
    "mw": (1e-3, "W"),
    "w": (1.0, "W"),
}
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<num>[-+]?\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>µA|uA|mA|mV|kV|kΩ|Ω|ohms?|volts?|amps?|mW|A|V|W|k)(?![A-Za-z]))?"
)
_COMPONENT_RE = re.compile(r"\b(?:LMP|[RDVCSL])\d+\b")

# the checker names parts only by ID; without this the LLM guesses (it called lamp LMP1 an LED)
_KINDS = {
    "R": "resistor",
    "D": "LED or diode",
    "LMP": "lamp",
    "V": "voltage source",
    "C": "capacitor",
    "S": "switch",
}
_KIND_WORDS = {
    "D": re.compile(r"\b(?:LEDs?|(?:light[- ]emitting )?diodes?)\b", re.I),
    "LMP": re.compile(r"\b(?:lamps?|(?:light ?)?bulbs?)\b", re.I),
}
# Evidence key suffix -> (multiplier to SI, dimension)
_KEY_SUFFIX: list[tuple[str, float, str]] = [
    ("_mA", 1e-3, "A"),
    ("_uA", 1e-6, "A"),
    ("_A", 1.0, "A"),
    ("_mV", 1e-3, "V"),
    ("_V", 1.0, "V"),
    ("_ohm", 1.0, "ohm"),
    ("_W", 1.0, "W"),
]


@lru_cache(maxsize=1)
def _cfg() -> dict[str, Any]:
    return load_yaml("verbalizer.yaml")


def extract_numbers(text: str) -> list[tuple[float, float | None, str | None, str]]:
    """Return (raw number, SI value or None, dimension or None, matched text)."""
    out: list[tuple[float, float | None, str | None, str]] = []
    for m in _NUMBER_RE.finditer(text):
        raw = float(m.group("num"))
        unit = m.group("unit")
        if unit:
            mult, dim = _UNIT_MULT[unit.lower()]
            out.append((raw, raw * mult, dim, m.group(0)))
        else:
            out.append((raw, None, None, m.group(0)))
    return out


def evidence_numbers(evidence: dict[str, Any]) -> list[tuple[float, float | None, str | None]]:
    """(raw value, SI value, dimension) for every numeric evidence entry."""
    out: list[tuple[float, float | None, str | None]] = []
    for key, val in prompt_evidence(evidence).items():
        if isinstance(val, bool) or not isinstance(val, int | float):
            continue
        for suffix, mult, dim in _KEY_SUFFIX:
            if key.endswith(suffix):
                out.append((float(val), float(val) * mult, dim))
                break
        else:
            out.append((float(val), None, None))
    return out


def _close(a: float, b: float) -> bool:
    tol = float(_cfg()["numeric_rel_tol"])
    return abs(a - b) <= max(tol * abs(b), 1e-12)


def number_allowed(
    num: tuple[float, float | None, str | None, str],
    allowed: list[tuple[float, float | None, str | None]],
) -> bool:
    raw, si, dim, _ = num
    for e_raw, e_si, e_dim in allowed:
        if si is not None:
            if e_si is not None and e_dim == dim and _close(abs(si), abs(e_si)):
                return True
            # unitless evidence (e.g. a count) cannot justify a number with a unit
        else:
            if _close(abs(raw), abs(e_raw)):
                return True
            if e_si is not None and _close(abs(raw), abs(e_si)):
                return True
    return False


def component_kinds(components: list[str]) -> dict[str, str]:
    """{"LMP1": "lamp"}: what each part is, for the prompts."""
    return {c: _KINDS.get(c.rstrip("0123456789"), "part") for c in components}


def prompt_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Evidence as the LLM sees it: solver noise such as 1.5e-9 mA becomes 0."""
    return {
        k: 0.0 if isinstance(val, float) and abs(val) < 1e-6 else val for k, val in evidence.items()
    }


def wrong_kind_words(text: str, components: list[str]) -> list[str]:
    """Words for a lamp or LED in a text about parts that are neither."""
    present = {c.rstrip("0123456789") for c in components}
    return [
        m.group(0) for k, rx in _KIND_WORDS.items() if k not in present and (m := rx.search(text))
    ]


def _words(s: str) -> int:
    return len(s.split())


# ------------------------------------------------------------------ the validator


def validate(bundle: FeedbackBundle, violations: list[Violation], hint_level: int = 3) -> list[str]:
    """Return a list of contract violations (empty list = valid)."""
    errors: list[str] = []
    cfg = _cfg()
    lim = cfg["limits"]
    by_id = {v.id: v for v in violations}
    seen: set[str] = set()
    all_numbers = [n for v in violations for n in evidence_numbers(v.evidence)]
    all_components = {c for v in violations for c in v.components}
    sk = skills()

    for msg in bundle.messages:
        v = by_id.get(msg.violation_id)
        if v is None:
            errors.append(f"unknown violation_id {msg.violation_id!r}")
            continue
        if msg.violation_id in seen:
            errors.append(f"duplicate message for {msg.violation_id}")
        seen.add(msg.violation_id)

        if _words(msg.title) > lim["title_words"]:
            errors.append(f"{v.id}: title longer than {lim['title_words']} words")
        if _words(msg.explanation) > lim["explanation_words"]:
            errors.append(f"{v.id}: explanation longer than {lim['explanation_words']} words")
        if msg.concept not in (v.skill, sk.get(v.skill, {}).get("label")):
            errors.append(f"{v.id}: concept {msg.concept!r} is not the skill of the violation")

        allowed = evidence_numbers(v.evidence)
        used = [n for s in msg.numbers_used for n in extract_numbers(s)]
        text = f"{msg.title} {msg.explanation}"
        for num in extract_numbers(text):
            if not number_allowed(num, allowed):
                errors.append(f"{v.id}: number {num[3]!r} not in evidence")
            elif not any(_close(abs(num[0]), abs(u[0])) for u in used):
                errors.append(f"{v.id}: number {num[3]!r} missing from numbers_used")
        for comp in _COMPONENT_RE.findall(text):
            if comp not in v.components:
                errors.append(f"{v.id}: mentions component {comp} not in the violation")
        if raw := re.search(r"\b[A-Za-z]+(?:_[A-Za-z]+)+\b", text):
            errors.append(f"{v.id}: raw field name {raw.group(0)!r} in the text")
        for word in wrong_kind_words(text, v.components):
            errors.append(f"{v.id}: calls a part {word!r}, which it is not")
        lowered = text.lower()
        if hint_level < 4:
            for pat in cfg["banned_below_l4"]:
                if re.search(pat, lowered):
                    errors.append(f"{v.id}: reveals the fix below L4 ({pat})")
        for pat in cfg["banned_always"]:
            if re.search(pat, lowered):
                errors.append(f"{v.id}: banned word ({pat})")

    for v in violations:
        if v.severity == "error" and v.id not in seen:
            errors.append(f"error violation {v.id} not covered")

    if _words(bundle.overall) > lim["overall_words"]:
        errors.append(f"overall longer than {lim['overall_words']} words")
    for num in extract_numbers(bundle.overall):
        if not number_allowed(num, all_numbers):
            errors.append(f"overall: number {num[3]!r} not in any evidence")
    for comp in _COMPONENT_RE.findall(bundle.overall):
        if comp not in all_components:
            errors.append(f"overall: mentions component {comp} not in any violation")
    for word in wrong_kind_words(bundle.overall, sorted(all_components)):
        errors.append(f"overall: calls a part {word!r}, which it is not")
    return errors


# ------------------------------------------------------------------ templates


def _fmt(val: Any) -> str:
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def message_template(v: Violation) -> str:
    """Catalogue wording; without numbers when a lamp resistance was assumed (ADR-0016)."""
    key = "template_assumed" if "assumed" in v.evidence else "template"
    return str(checks_catalogue()[v.check_id][key])


def template_message(v: Violation) -> FeedbackMessage:
    meta = checks_catalogue()[v.check_id]
    fields = {k: _fmt(val) for k, val in v.evidence.items()}
    fields["components"] = " and ".join(v.components) if v.components else "this part"
    try:
        text = message_template(v).format(**fields)
    except (KeyError, IndexError):
        text = f"{meta['name']}: {fields['components']}."
    numbers = [n[3] for n in extract_numbers(text)]
    return FeedbackMessage(
        violation_id=v.id,
        title=meta["name"],
        explanation=text,
        concept=skills().get(v.skill, {}).get("label", v.skill),
        numbers_used=numbers,
        source="template",
    )


def template_bundle(violations: list[Violation]) -> FeedbackBundle:
    msgs = [template_message(v) for v in violations]
    n_err = sum(1 for v in violations if v.severity == "error")
    if not violations:
        overall = "The simulator found no problems with this circuit."
    elif n_err:
        overall = "The simulator found something to look at in your circuit."
    else:
        overall = "Your circuit works; here are some notes."
    return FeedbackBundle(messages=msgs, overall=overall)


# ------------------------------------------------------------------ entry point


def _violation_payload(violations: list[Violation]) -> str:
    sk = skills()
    return json.dumps(
        [
            {
                "violation_id": v.id,
                "check": checks_catalogue()[v.check_id]["name"],
                "severity": v.severity,
                "skill_label": sk.get(v.skill, {}).get("label", v.skill),
                "components": v.components,
                "component_kinds": component_kinds(v.components),
                "evidence": prompt_evidence(v.evidence),
            }
            for v in violations
        ],
        indent=1,
    )


def verbalize(
    violations: list[Violation],
    client: LLMClient | None = None,
    student_level: str = "a_level",
    hint_level: int = 3,
    language: str = "en",
) -> tuple[FeedbackBundle, dict[str, Any]]:
    """Return (validated bundle, report). report = {source, attempts, errors}."""
    report: dict[str, Any] = {"source": "template", "attempts": 0, "errors": []}
    if not violations or client is None:
        return template_bundle(violations), report

    variables = {
        "student_level": student_level,
        "hint_level": hint_level,
        "language": language,
        "violations_json": _violation_payload(violations),
    }
    for attempt in range(2):
        report["attempts"] = attempt + 1
        try:
            raw = client.complete("verbalizer", variables, _LLMBundle)
        except (LLMUnavailable, ValueError) as exc:
            report["errors"].append(f"llm: {exc}")
            break
        bundle = FeedbackBundle(
            messages=[FeedbackMessage(**m.model_dump(), source="llm") for m in raw.messages],
            overall=raw.overall,
        )
        errs = validate(bundle, violations, hint_level)
        if not errs:
            report["source"] = "llm"
            return bundle, report
        report["errors"].extend(errs)
        variables["violations_json"] = (
            _violation_payload(violations)
            + "\n\nYOUR PREVIOUS ANSWER WAS REJECTED BY THE VALIDATOR:\n- "
            + "\n- ".join(errs)
        )
    return template_bundle(violations), report
