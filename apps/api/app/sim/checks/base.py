"""Shared types and helpers for constraint checks (docs/06 §3)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.config import checks_catalogue, components_cfg, thresholds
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


def with_other_lamps(netlist: Netlist, sim: SimResult) -> SimResult | None:
    """The same circuit with unlabelled lamps at twice the assumed resistance (ADR-0016).

    None when no lamp resistance was assumed. A number that changes between the two runs rests on
    our assumption, so it must not be shown to the student or held against them.
    """
    from app.sim.spice import simulate  # local import: avoid a cycle at module load

    if not sim.nominal_values:
        return None
    ohm = 2 * float(components_cfg()["lamp"]["default_ohm"])
    comps = [
        c.model_copy(update={"value_si": ohm}) if c.id in sim.nominal_values else c
        for c in netlist.components
    ]
    return simulate(netlist.model_copy(update={"components": comps}), engine=sim.engine)


def differs(a: float, b: float) -> bool:
    return abs(a - b) > 0.01 * max(abs(a), abs(b))
