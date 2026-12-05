from __future__ import annotations

from app.schemas import KIND_ROLES, LOAD_KINDS, Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    for c in netlist.components:
        if c.kind not in LOAD_KINDS:
            continue
        r1, r2 = KIND_ROLES[c.kind]
        n1, n2 = netlist.net_of(c, r1), netlist.net_of(c, r2)
        if n1 is not None and n1 == n2:
            out.append(make("C07_COMPONENT_SHORTED", [c.id], {"net": n1}, [n1]))
    return out
