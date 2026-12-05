"""C03: source short-circuited.

Fires when (a) + and - sit on the same net, (b) they are joined only through closed switches,
or (c) the simulated source current exceeds `short_current_A` and is NOT mostly flowing through
a diode/LED (that case is C05, a missing current-limiting resistor, not a short).
"""

from __future__ import annotations

from app.schemas import DIODE_KINDS, SOURCE_KINDS, Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make, r3


def _switch_groups(netlist: Netlist) -> dict[str, str]:
    parent: dict[str, str] = {n.id: n.id for n in netlist.nets}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for c in netlist.components:
        if c.kind == "switch_closed":
            a, b = netlist.net_of(c, "a"), netlist.net_of(c, "b")
            if a and b:
                parent[find(a)] = find(b)
    return {n: find(n) for n in parent}


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    limit = float(ctx.th["short_current_A"])
    groups = _switch_groups(netlist)
    for c in netlist.components:
        if c.kind not in SOURCE_KINDS:
            continue
        pos, neg = netlist.net_of(c, "pos"), netlist.net_of(c, "neg")
        if pos is None or neg is None:
            continue
        if pos == neg:
            out.append(make("C03_SOURCE_SHORTED", [c.id], {"same_net": True}, [pos]))
            continue
        if groups.get(pos) == groups.get(neg):
            switches = [s.id for s in netlist.components if s.kind == "switch_closed"]
            out.append(
                make(
                    "C03_SOURCE_SHORTED",
                    sorted([c.id, *switches]),
                    {"same_net": False, "via_closed_switch": True},
                    [pos, neg],
                )
            )
            continue
        if sim is not None and sim.ok and not sim.placeholder_values:
            i = abs(sim.branch_i.get(c.id, 0.0))
            diode_i = max(
                (
                    abs(sim.branch_i.get(d.id, 0.0))
                    for d in netlist.components
                    if d.kind in DIODE_KINDS
                ),
                default=0.0,
            )
            if i > limit and diode_i < 0.5 * i:
                out.append(
                    make(
                        "C03_SOURCE_SHORTED",
                        [c.id],
                        {"same_net": False, "I_source_A": r3(i), "short_current_A": limit},
                        [pos, neg],
                    )
                )
    return out
