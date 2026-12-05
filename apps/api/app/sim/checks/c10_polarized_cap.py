from __future__ import annotations

from app.schemas import Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make, r3


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    if sim is None or not sim.ok:
        return []
    out: list[Violation] = []
    for c in netlist.components:
        if c.kind != "capacitor" or not c.polarized:
            continue
        p, n = netlist.net_of(c, "a"), netlist.net_of(c, "b")
        if p is None or n is None:
            continue
        v = sim.node_v.get(p, 0.0) - sim.node_v.get(n, 0.0)
        if v < -0.05:
            out.append(make("C10_POLARIZED_CAP_REVERSED", [c.id], {"V_reverse_V": r3(-v)}, [p, n]))
    return out
