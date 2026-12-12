from __future__ import annotations

from app.schemas import LOAD_KINDS, SOURCE_KINDS, Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make, r3
from app.sim.spice import simulate


def _only_capacitor_blocks(netlist: Netlist, source_id: str, eps: float) -> bool:
    """True if the loop is complete and current stops only because a capacitor blocks DC."""
    if not any(c.kind == "capacitor" for c in netlist.components):
        return False
    through = netlist.model_copy(
        update={
            "components": [
                c.model_copy(update={"kind": "resistor", "value_si": None})
                if c.kind == "capacitor"
                else c
                for c in netlist.components
            ]
        }
    )
    sim = simulate(through)
    return sim.ok and abs(sim.branch_i.get(source_id, 0.0)) >= eps


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    # Existence question ("does any current flow?") is fine with placeholder values.
    if sim is None or not sim.ok:
        ctx.skipped["C06_OPEN_CIRCUIT"] = "simulation unavailable"
        return []
    if not any(c.kind in LOAD_KINDS - {"capacitor"} for c in netlist.components):
        return []
    eps = float(ctx.th["source_on_current_mA"]) / 1000.0
    out: list[Violation] = []
    for c in netlist.components:
        if c.kind not in SOURCE_KINDS:
            continue
        i = sim.branch_i.get(c.id, 0.0)
        if abs(i) < eps and not _only_capacitor_blocks(netlist, c.id, eps):
            out.append(make("C06_OPEN_CIRCUIT", [c.id], {"I_source_mA": r3(abs(i) * 1000)}))
    return out
