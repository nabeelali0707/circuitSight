from __future__ import annotations

from app.schemas import SOURCE_KINDS, Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    if any(c.kind == "ground" for c in netlist.components):
        return []
    sources = [c.id for c in netlist.components if c.kind in SOURCE_KINDS]
    if not sources:
        return []
    ref = netlist.net_of(netlist.component(sources[0]), "neg")
    return [make("C02_NO_GROUND_SYMBOL", sources[:1], {"reference_net": ref}, [ref] if ref else [])]
