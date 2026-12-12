from __future__ import annotations

from app.schemas import Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, differs, make, r3, sim_usable, with_other_lamps


def check(netlist: Netlist, sim: SimResult | None, ctx: CheckContext) -> list[Violation]:
    if not sim_usable(sim, ctx, "C05_NO_CURRENT_LIMIT"):
        return []
    assert sim is not None
    imax_ma = float(ctx.th["led_imax_mA"])
    alt = with_other_lamps(netlist, sim)
    out: list[Violation] = []
    for c in netlist.components:
        if c.kind != "led":
            continue
        i_ma = sim.branch_i.get(c.id, 0.0) * 1000
        if i_ma > imax_ma:
            if alt and differs(i_ma, alt.branch_i.get(c.id, 0.0) * 1000):
                ctx.skipped["C05_NO_CURRENT_LIMIT"] = "missing values: " + ",".join(
                    sim.nominal_values
                )
                continue
            out.append(
                make("C05_NO_CURRENT_LIMIT", [c.id], {"I_D_mA": r3(i_ma), "led_imax_mA": imax_ma})
            )
    return out
