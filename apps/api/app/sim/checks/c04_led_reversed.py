"""C04: diode drawn backwards. Evidence comes from a counterfactual simulation (docs/06 §3)."""

from __future__ import annotations

from typing import Any

from app.schemas import DIODE_KINDS, Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make, r3, sim_usable
from app.sim.edits import Edit, apply_edit


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    from app.sim.spice import simulate  # local import: avoid a cycle at module load

    if not sim_usable(sim, ctx, "C04_LED_REVERSED"):
        return []
    assert sim is not None
    ion = float(ctx.th["led_ion_mA"]) / 1000.0
    out: list[Violation] = []
    for c in netlist.components:
        if c.kind not in DIODE_KINDS:
            continue
        a, k = netlist.net_of(c, "anode"), netlist.net_of(c, "cathode")
        if a is None or k is None or a == k:
            continue
        i_d = sim.branch_i.get(c.id, 0.0)
        if i_d >= ion:
            continue
        flipped = simulate(apply_edit(netlist, Edit(op="flip", component=c.id)), engine=sim.engine)
        if not flipped.ok:
            continue
        i_f = flipped.branch_i.get(c.id, 0.0)
        if i_f < ion:
            continue
        vak = sim.node_v.get(a, 0.0) - sim.node_v.get(k, 0.0)
        evidence: dict[str, Any] = {
            "I_D_as_drawn_mA": r3(max(i_d, 0.0) * 1000),
            "V_AK_as_drawn_V": r3(vak),
            "I_D_if_flipped_mA": r3(i_f * 1000),
            "led_ion_mA": float(ctx.th["led_ion_mA"]),
            "anode_net": a,
            "cathode_net": k,
        }
        if sim.nominal_values:  # the direction is certain, the size of the current is not
            del evidence["I_D_if_flipped_mA"]
            evidence["assumed"] = ", ".join(sim.nominal_values)
        out.append(make("C04_LED_REVERSED", [c.id], evidence, [a, k]))
    return out
