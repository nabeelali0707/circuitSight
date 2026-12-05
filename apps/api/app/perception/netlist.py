"""Wire groups + terminals -> Netlist (docs/05 §5).

- Union-find over terminal ids; every wire group is unioned.
- Switches stay components (closed = 1 mOhm in sim, open = open) instead of being unioned, so
  the UI can toggle them and C03 can see shorts made through a closed switch. docs/05 §5 allows
  either; keeping the component is the reversible choice.
- Ground: the ground symbol's net is N0; else the negative terminal of the single source is the
  reference (C02 then adds an info note).
- Net naming: N0 ground, then N1..Nk left-to-right, top-to-bottom by first terminal (stable UI).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from app.schemas import SOURCE_KINDS, Component, Net, Netlist


class PerceptionError(RuntimeError):
    """Domain error for perception failures (converted to graph states, never 500s)."""


class UnionFind:
    def __init__(self, items: Iterable[str] = ()) -> None:
        self.parent: dict[str, str] = {}
        for i in items:
            self.add(i)

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic: smaller id becomes the root
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for x in self.parent:
            out.setdefault(self.find(x), []).append(x)
        return out


@dataclass
class NetlistReport:
    netlist: Netlist
    unattached: list[str] = field(default_factory=list)  # terminal ids touching no wire
    issues: list[str] = field(default_factory=list)  # perception warnings (never student errors)
    ground_from_symbol: bool = False


def build_netlist(components: list[Component], wire_groups: list[set[str]]) -> NetlistReport:
    term_xy: dict[str, tuple[float, float]] = {}
    for c in components:
        for t in c.terminals:
            if t.id in term_xy:
                raise PerceptionError(f"duplicate terminal id {t.id}")
            term_xy[t.id] = t.xy

    issues: list[str] = []
    uf = UnionFind()
    attached: set[str] = set()
    for group in wire_groups:
        members = sorted(g for g in group if g in term_xy)
        unknown = set(group) - set(term_xy)
        if unknown:
            issues.append(f"wire group references unknown terminals {sorted(unknown)}")
        if not members:
            continue
        attached.update(members)
        for m in members[1:]:
            uf.union(members[0], m)
        uf.add(members[0])

    unattached = sorted(t for t in term_xy if t not in attached)
    groups = list(uf.groups().values())

    # --- choose ground
    ground_root: str | None = None
    from_symbol = False
    for c in components:
        if c.kind == "ground":
            gt = c.terminal("gnd")
            if gt is not None and gt.id in attached:
                ground_root = uf.find(gt.id)
                from_symbol = True
                break
    if ground_root is None:
        sources = [c for c in components if c.kind in SOURCE_KINDS]
        if len(sources) >= 1:
            neg = sources[0].terminal("neg")
            if neg is not None and neg.id in attached:
                ground_root = uf.find(neg.id)

    # --- stable naming
    def first_pos(members: list[str]) -> tuple[float, float, str]:
        x, y = min((term_xy[m][0], term_xy[m][1]) for m in members)
        return (x, y, min(members))

    others = sorted(
        (g for g in groups if ground_root is None or uf.find(g[0]) != ground_root),
        key=first_pos,
    )
    nets: list[Net] = []
    if ground_root is not None:
        gmembers = next(g for g in groups if uf.find(g[0]) == ground_root)
        nets.append(Net(id="N0", terminals=sorted(gmembers), is_ground=from_symbol))
    for i, g in enumerate(others, start=1):
        nets.append(Net(id=f"N{i}", terminals=sorted(g)))

    # --- validation (perception-level; shorted parts are a CHECK, not an issue here)
    seen: dict[str, str] = {}
    for n in nets:
        for tid in n.terminals:
            if tid in seen:
                raise PerceptionError(f"terminal {tid} in two nets")
            seen[tid] = n.id
    for tid in unattached:
        issues.append(f"terminal {tid} is not attached to any wire")

    netlist = Netlist(
        components=components, nets=nets, ground_net="N0" if ground_root is not None else None
    )
    return NetlistReport(netlist, unattached, issues, from_symbol)
