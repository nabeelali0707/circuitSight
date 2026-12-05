"""Component alignment between a system's naming and the ground truth (docs/11 §4).

- Netlist systems (S, B1): optimal graph edit path between the two netlist graphs gives a
  component mapping that respects kinds and terminal roles.
- Systems without a netlist (B0): match the name the system used (drawers write labels such as
  "R1" next to each symbol), else back off to the component kind when it is unique in the gold.
"""

from __future__ import annotations

import re
from typing import Any

import networkx as nx
from app.perception.scoring import to_graph
from app.schemas import Netlist

from eval.score import Pair

_PREFIX_KIND = {
    "R": {"resistor"},
    "D": {"led", "diode"},
    "V": {"battery", "dc_source"},
    "B": {"battery"},
    "S": {"switch_open", "switch_closed"},
    "C": {"capacitor"},
    "LMP": {"lamp"},
    "L": {"lamp"},  # baselines often say L1 for a lamp
}


def _edit_paths(a: nx.Graph, b: nx.Graph, timeout: float) -> Any:
    return nx.optimize_edit_paths(
        a,
        b,
        node_match=lambda x, y: x["kind"] == y["kind"],
        edge_match=lambda x, y: x["role"] == y["role"],
        timeout=timeout,
    )


def graph_distance(pred: Netlist, gold: Netlist, timeout: float = 2.0) -> float:
    best = float("inf")
    for _, _, cost in _edit_paths(to_graph(pred), to_graph(gold), timeout):
        best = min(best, cost)
    return best


def align_netlists(pred: Netlist, gold: Netlist, timeout: float = 2.0) -> dict[str, str]:
    """pred component id -> gold component id (only kind-preserving matches)."""
    a, b = to_graph(pred), to_graph(gold)
    best: tuple[float, list[tuple[Any, Any]]] | None = None
    for node_path, _, cost in _edit_paths(a, b, timeout):
        if best is None or cost < best[0]:
            best = (cost, list(node_path))
    mapping: dict[str, str] = {}
    for u, v in best[1] if best else []:
        if u is None or v is None or u[0] != "comp" or v[0] != "comp":
            continue
        if a.nodes[u]["kind"] == b.nodes[v]["kind"]:
            mapping[u[1]] = v[1]
    return mapping


def _kind_of_name(name: str) -> set[str]:
    m = re.match(r"^(LMP|[A-Z])", name.upper())
    return _PREFIX_KIND.get(m.group(1), set()) if m else set()


def align_by_label(names: set[str], gold: Netlist) -> dict[str, str]:
    gold_ids = {c.id for c in gold.components}
    mapping: dict[str, str] = {}
    for n in names:
        if n in gold_ids:
            mapping[n] = n
            continue
        kinds = _kind_of_name(n)
        cands = [c.id for c in gold.components if c.kind in kinds]
        if len(cands) == 1:
            mapping[n] = cands[0]
    return mapping


def map_pairs(pairs: set[Pair], mapping: dict[str, str]) -> set[Pair]:
    return {(t, mapping.get(c, f"?{c}")) for t, c in pairs}


__all__ = ["align_by_label", "align_netlists", "graph_distance", "map_pairs"]
