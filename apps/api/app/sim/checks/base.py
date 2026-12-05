"""Shared types and helpers for constraint checks (docs/06 §3)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.config import checks_catalogue, thresholds
from app.schemas import Netlist, SimResult, Violation


@dataclass
class CheckContext:
    th: dict[str, Any] = field(default_factory=thresholds)
    confirmed_dangling: list[str] = field(default_factory=list)  # terminal ids (HITL: intentional)
    skipped: dict[str, str] = field(default_factory=dict)  # check_id -> reason


CheckFn = Callable[[Netlist, SimResult | None, CheckContext], list[Violation]]


def r3(x: float) -> float:
    """Round to 3 significant figures so evidence numbers read naturally (14.9 mA)."""
    if x == 0 or x != x:
        return 0.0
    return float(f"{x:.3g}")


def make(
    check_id: str,
    components: list[str],
    evidence: dict[str, Any],
    nets: list[str] | None = None,
) -> Violation:
    meta = checks_catalogue()[check_id]
    return Violation(
        id="",
        check_id=check_id,
        severity=meta["severity"],
        skill=meta["skill"],
        components=components,
        nets=nets or [],
        evidence=evidence,
        source={"structural": "structural", "simulation": "simulation", "claim": "claim"}[
            meta["type"]
        ],
    )


def sim_usable(sim: SimResult | None, ctx: CheckContext, check_id: str) -> bool:
    if sim is None or not sim.ok:
        ctx.skipped[check_id] = "simulation unavailable"
        return False
    if sim.placeholder_values:
        ctx.skipped[check_id] = "missing values: " + ",".join(sim.placeholder_values)
        return False
    return True
