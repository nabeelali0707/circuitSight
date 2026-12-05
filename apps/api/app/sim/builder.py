"""Build a Netlist from a compact, human-writable description.

Used by golden decks, tests, the eval variant generator and MCP examples:

    build([("V1", "battery", 9, "N1", "N0"),
           ("R1", "resistor", 1000, "N1", "N2"),
           ("D1", "led", None, "N2", "N0")], ground="N0")

Each tuple is (id, kind, value, net_of_first_role, net_of_second_role) where the role order is
KIND_ROLES[kind] (a/b, anode/cathode, pos/neg). Ground symbols are (id, "ground", None, net).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from app.schemas import KIND_ROLES, Component, Net, Netlist, Terminal

Spec = Sequence[Any]


def build(specs: Iterable[Spec], ground: str | None = "N0", **comp_kw: dict[str, Any]) -> Netlist:
    components: list[Component] = []
    members: dict[str, list[str]] = {}
    for spec in specs:
        cid, kind, value, *nets = spec
        roles = KIND_ROLES[kind]
        if len(nets) != len(roles):
            raise ValueError(f"{cid}: {kind} needs {len(roles)} nets, got {len(nets)}")
        terms = []
        for role, net in zip(roles, nets, strict=True):
            tid = f"{cid}.{role}"
            terms.append(Terminal(id=tid, role=role))  # type: ignore[arg-type]
            if net is not None:
                members.setdefault(net, []).append(tid)
        extra = comp_kw.get(cid, {})
        components.append(
            Component(id=cid, kind=kind, value_si=value, terminals=terms, **extra)
        )
    has_gnd_symbol = any(c.kind == "ground" for c in components)
    nets = [
        Net(id=nid, terminals=tids, is_ground=(nid == ground and has_gnd_symbol))
        for nid, tids in members.items()
    ]
    return Netlist(components=components, nets=nets, ground_net=ground)
