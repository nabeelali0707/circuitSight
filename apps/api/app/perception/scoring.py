"""Netlist comparison metrics (docs/05 §7): exact match via labelled graph isomorphism, net F1.

A netlist becomes a bipartite graph: component nodes (labelled by kind) and net nodes; edges
carry the terminal role so a reversed LED is NOT isomorphic to a forward one.
"""

from __future__ import annotations

from itertools import combinations

import networkx as nx

from app.schemas import Netlist

_IGNORE = {"junction"}


def to_graph(netlist: Netlist) -> nx.Graph:
    g = nx.Graph()
    tnet = netlist.terminal_net()
    for n in netlist.nets:
        g.add_node(("net", n.id), kind="net")
    for c in netlist.components:
        if c.kind in _IGNORE:
            continue
        kind = "switch" if c.kind.startswith("switch") else c.kind
        g.add_node(("comp", c.id), kind=kind)
        for t in c.terminals:
            net = tnet.get(t.id)
            if net is not None:
                g.add_edge(("comp", c.id), ("net", net), role=t.role)
    # drop nets with no component edges (empty)
    g.remove_nodes_from([n for n in list(g) if n[0] == "net" and g.degree(n) == 0])
    return g


def exact_match(pred: Netlist, gold: Netlist) -> bool:
    return bool(
        nx.is_isomorphic(
            to_graph(pred),
            to_graph(gold),
            node_match=lambda a, b: a["kind"] == b["kind"],
            edge_match=lambda a, b: a["role"] == b["role"],
        )
    )


def _same_net_pairs(netlist: Netlist) -> set[frozenset[str]]:
    pairs: set[frozenset[str]] = set()
    for n in netlist.nets:
        for a, b in combinations(sorted(n.terminals), 2):
            pairs.add(frozenset((a, b)))
    return pairs


def net_f1(pred: Netlist, gold: Netlist) -> float:
    """F1 over terminal pairs that share a net (assumes matching terminal ids)."""
    p, g = _same_net_pairs(pred), _same_net_pairs(gold)
    if not p and not g:
        return 1.0
    tp = len(p & g)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(g)
    return 2 * prec * rec / (prec + rec)
