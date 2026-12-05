"""Per-skill Bayesian Knowledge Tracing (docs/07 §4).

Parameters in skills.yaml are PLACEHOLDERS (0.3/0.15/0.2/0.1), not fitted; the thesis must say so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.config import skills

Outcome = Literal["correct", "incorrect", "partial"]


@dataclass(frozen=True)
class BKTParams:
    p_init: float
    p_learn: float
    p_guess: float
    p_slip: float


def params(skill: str) -> BKTParams:
    s = skills().get(skill)
    if s is None:
        raise KeyError(f"unknown skill {skill!r}")
    return BKTParams(
        float(s["p_init"]), float(s["p_learn"]), float(s["p_guess"]), float(s["p_slip"])
    )


def update(p: float, outcome: Outcome, prm: BKTParams, partial_credit: float = 0.5) -> float:
    """One BKT step: Bayesian posterior given the observation, then the learning transition."""
    pc = p * (1 - prm.p_slip) / (p * (1 - prm.p_slip) + (1 - p) * prm.p_guess)
    pi = p * prm.p_slip / (p * prm.p_slip + (1 - p) * (1 - prm.p_guess))
    if outcome == "correct":
        post = pc
    elif outcome == "incorrect":
        post = pi
    else:
        post = partial_credit * pc + (1 - partial_credit) * pi
    return post + (1 - post) * prm.p_learn


def exercised_skills(component_kinds: set[str], had_claims: bool) -> set[str]:
    """Skills a circuit exercises (an LED exercises diode_polarity, etc.)."""
    out = {"circuit_continuity", "short_circuit"}
    if component_kinds & {"led", "diode"}:
        out |= {"diode_polarity", "current_limiting"}
    if component_kinds & {"battery", "dc_source"}:
        out.add("source_polarity")
    if "capacitor" in component_kinds:
        out.add("component_polarity")
    if had_claims:
        out |= {"ohms_law", "voltage_divider"}
    return out


def outcomes_for(exercised: set[str], violated: set[str]) -> dict[str, Outcome]:
    return {s: ("incorrect" if s in violated else "correct") for s in sorted(exercised | violated)}
