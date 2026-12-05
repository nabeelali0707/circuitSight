"""Check catalogue runner: run every check, apply root-cause suppression, order, number.

docs/06 §3. The returned Violation list is the ONLY source of truth for feedback.
"""

from __future__ import annotations

from app.config import checks_catalogue
from app.schemas import Claim, Netlist, SimResult, Violation
from app.sim.checks import (
    c01_floating_node,
    c02_no_ground,
    c03_source_shorted,
    c04_led_reversed,
    c05_no_current_limit,
    c06_open_circuit,
    c07_component_shorted,
    c08_sources_opposing,
    c09_dangling_confirmed,
    c10_polarized_cap,
)
from app.sim.checks.base import CheckContext, CheckFn

REGISTRY: dict[str, CheckFn] = {
    "C01_FLOATING_NODE": c01_floating_node.check,
    "C02_NO_GROUND_SYMBOL": c02_no_ground.check,
    "C03_SOURCE_SHORTED": c03_source_shorted.check,
    "C04_LED_REVERSED": c04_led_reversed.check,
    "C05_NO_CURRENT_LIMIT": c05_no_current_limit.check,
    "C06_OPEN_CIRCUIT": c06_open_circuit.check,
    "C07_COMPONENT_SHORTED": c07_component_shorted.check,
    "C08_SOURCES_OPPOSING": c08_sources_opposing.check,
    "C09_DANGLING_TERMINAL": c09_dangling_confirmed.check,
    "C10_POLARIZED_CAP_REVERSED": c10_polarized_cap.check,
}


def suppress_and_order(violations: list[Violation]) -> list[Violation]:
    cat = checks_catalogue()
    fired = {v.check_id for v in violations}
    suppressed: set[str] = set()
    for cid in fired:
        suppressed.update(cat[cid].get("suppresses", []))
    kept = [v for v in violations if v.check_id not in suppressed]
    kept.sort(key=lambda v: (cat[v.check_id]["priority"], v.components))
    return [v.model_copy(update={"id": f"V-{i:03d}"}) for i, v in enumerate(kept, start=1)]


def run_structural_and_sim(
    netlist: Netlist, sim: SimResult | None, ctx: CheckContext | None = None
) -> list[Violation]:
    ctx = ctx or CheckContext()
    cat = checks_catalogue()
    out: list[Violation] = []
    for check_id, fn in REGISTRY.items():
        if check_id not in cat:
            continue
        out.extend(fn(netlist, sim, ctx))
    return out


def run_checks(
    netlist: Netlist,
    sim: SimResult | None,
    claims: list[Claim] | None = None,
    ctx: CheckContext | None = None,
    labels: dict[str, str] | None = None,
) -> list[Violation]:
    from app.sim.claims import compare_claims

    ctx = ctx or CheckContext()
    raw = run_structural_and_sim(netlist, sim, ctx)
    raw.extend(compare_claims(claims or [], netlist, sim, ctx, labels))
    return suppress_and_order(raw)


__all__ = ["REGISTRY", "CheckContext", "run_checks", "suppress_and_order"]
