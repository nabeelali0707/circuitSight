from __future__ import annotations

from app.schemas import Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make, r3, sim_usable


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    if not sim_usable(sim, ctx, "C10_POLARIZED_CAP_REVERSED"):
        return []
    assert sim is not None
    out: list[Violation] = []
    for c in netlist.components:
        if c.kind != "capacitor" or not c.polarized:
            continue
        p, n = netlist.net_of(c, "a"), netlist.net_of(c, "b")
        if p is None or n is None:
            continue
        v = sim.node_v.get(p, 0.0) - sim.node_v.get(n, 0.0)
        if v < -0.05:
            evidence: dict[str, float | str] = {"V_reverse_V": r3(-v)}
            if sim.nominal_values:
                evidence = {"assumed": ", ".join(sim.nominal_values)}
            out.append(make("C10_POLARIZED_CAP_REVERSED", [c.id], evidence, [p, n]))
    return out
