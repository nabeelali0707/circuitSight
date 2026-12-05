from __future__ import annotations

from app.schemas import Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    owner = {t.id: c for c in netlist.components for t in c.terminals}
    out: list[Violation] = []
    for net in netlist.nets:
        if net.is_ground or net.id == netlist.ground_net or len(net.terminals) != 1:
            continue
        comp = owner.get(net.terminals[0])
        if comp is None or comp.kind in ("ground", "junction"):
            continue
        out.append(make("C01_FLOATING_NODE", [comp.id], {"net": net.id}, [net.id]))
    return out
