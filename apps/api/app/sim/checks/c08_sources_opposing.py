from __future__ import annotations

from app.schemas import SOURCE_KINDS, Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    owner = {t.id: (c, t.role) for c in netlist.components for t in c.terminals}
    out: list[Violation] = []
    for net in netlist.nets:
        if len(net.terminals) != 2:
            continue
        (c1, role1), (c2, role2) = (owner.get(t, (None, None)) for t in net.terminals)
        if c1 is None or c2 is None or c1.id == c2.id:
            continue
        if c1.kind in SOURCE_KINDS and c2.kind in SOURCE_KINDS and role1 == role2:
            out.append(
                make(
                    "C08_SOURCES_OPPOSING",
                    sorted([c1.id, c2.id]),
                    {"shared_net": net.id, "shared_terminal": role1},
                    [net.id],
                )
            )
    return out
