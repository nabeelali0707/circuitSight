from __future__ import annotations

from app.schemas import Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    """Only HITL-confirmed dangling terminals become student-facing (blame the ink otherwise)."""
    attached = set(netlist.terminal_net())
    confirmed = set(ctx.confirmed_dangling)
    out: list[Violation] = []
    for c in netlist.components:
        for t in c.terminals:
            if t.id not in attached and t.id in confirmed:
                out.append(make("C09_DANGLING_TERMINAL", [c.id], {"terminal": t.id}))
    return out
