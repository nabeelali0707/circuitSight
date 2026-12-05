"""Netlist edits for counterfactual simulation (C04 evidence, what-if sliders, MCP)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from app.schemas import Netlist, SimResult

_FLIP = {"anode": "cathode", "cathode": "anode", "pos": "neg", "neg": "pos", "a": "b", "b": "a"}


class Edit(BaseModel):
    op: Literal["flip", "remove", "set_value", "toggle_switch"]
    component: str
    value: float | None = None


class EditError(ValueError):
    pass


def apply_edit(netlist: Netlist, edit: Edit) -> Netlist:
    nl = netlist.model_copy(deep=True)
    try:
        comp = nl.component(edit.component)
    except KeyError as exc:
        raise EditError(f"unknown component {edit.component}") from exc

    if edit.op == "flip":
        for t in comp.terminals:
            if t.role in _FLIP:
                t.role = _FLIP[t.role]  # type: ignore[assignment]
        if comp.polarity == "a_to_b":
            comp.polarity = "b_to_a"
        elif comp.polarity == "b_to_a":
            comp.polarity = "a_to_b"
    elif edit.op == "remove":
        term_ids = {t.id for t in comp.terminals}
        nl.components = [c for c in nl.components if c.id != comp.id]
        for n in nl.nets:
            n.terminals = [t for t in n.terminals if t not in term_ids]
    elif edit.op == "set_value":
        if edit.value is None or edit.value <= 0:
            raise EditError("set_value needs a positive value")
        comp.value_si = float(edit.value)
        comp.value_nominal = False
    elif edit.op == "toggle_switch":
        if comp.kind == "switch_open":
            comp.kind = "switch_closed"
        elif comp.kind == "switch_closed":
            comp.kind = "switch_open"
        else:
            raise EditError(f"{comp.id} is not a switch")
    return nl


def delta(before: SimResult, after: SimResult) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {"node_v": {}, "branch_i": {}}
    for k in set(before.node_v) | set(after.node_v):
        out["node_v"][k] = after.node_v.get(k, 0.0) - before.node_v.get(k, 0.0)
    for k in set(before.branch_i) | set(after.branch_i):
        out["branch_i"][k] = after.branch_i.get(k, 0.0) - before.branch_i.get(k, 0.0)
    return out
