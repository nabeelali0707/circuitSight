"""Pure-NumPy DC modified nodal analysis (fallback + cross-check for ngspice). docs/06 §2.

- R and V sources are stamped directly.
- Diodes/LEDs use a piecewise-linear model: off = open, on = Vf in series with Rs (stamped as a
  Norton equivalent). All 2^k on/off states are tried in a fixed order and the first
  self-consistent one is returned (k is small for v1 circuits).
- A tiny conductance (gmin) from every node to ground keeps floating nets solvable, like
  SPICE's RSHUNT option.
"""

from __future__ import annotations

import itertools

import numpy as np
import numpy.typing as npt

from app.schemas import Netlist, SimResult
from app.sim.elements import Circuit, SimulationError, lower

GMIN = 1e-12
MAX_DIODES = 10
_EPS_I = 1e-9
_EPS_V = 1e-6


def _solve_state(
    circuit: Circuit, idx: dict[str, int], on: dict[str, bool]
) -> tuple[npt.NDArray[np.float64], dict[str, float]]:
    n = len(idx)
    vsrc = [e for e in circuit.elements if e.kind == "V"]
    m = len(vsrc)
    a = np.zeros((n + m, n + m))
    z = np.zeros(n + m)

    def stamp_g(p: str, q: str, g: float) -> None:
        ip, iq = idx.get(p), idx.get(q)
        if ip is not None:
            a[ip, ip] += g
        if iq is not None:
            a[iq, iq] += g
        if ip is not None and iq is not None:
            a[ip, iq] -= g
            a[iq, ip] -= g

    for i in range(n):
        a[i, i] += GMIN

    for e in circuit.elements:
        if e.kind == "R":
            stamp_g(e.n_plus, e.n_minus, 1.0 / e.value)
        elif e.kind == "D" and on[e.name]:
            g = 1.0 / e.rs
            stamp_g(e.n_plus, e.n_minus, g)
            ip, iq = idx.get(e.n_plus), idx.get(e.n_minus)
            if ip is not None:
                z[ip] += g * e.vf
            if iq is not None:
                z[iq] -= g * e.vf

    for k, e in enumerate(vsrc):
        row = n + k
        ip, iq = idx.get(e.n_plus), idx.get(e.n_minus)
        if ip is not None:
            a[ip, row] += 1.0
            a[row, ip] += 1.0
        if iq is not None:
            a[iq, row] -= 1.0
            a[row, iq] -= 1.0
        z[row] = e.value

    try:
        x = np.linalg.solve(a, z)
    except np.linalg.LinAlgError as exc:
        raise SimulationError(f"singular circuit matrix: {exc}") from exc
    if not np.all(np.isfinite(x)):
        raise SimulationError("non-finite solution")
    # MNA unknown for a source is the current entering its + node from the source branch
    # (i.e. flowing + -> - through the source). Delivered current = -that.
    src_i = {e.name: float(-x[n + k]) for k, e in enumerate(vsrc)}
    return x[:n], src_i


def solve(circuit: Circuit) -> SimResult:
    nodes = [nid for nid in circuit.nets if nid != circuit.ground]
    idx = {nid: i for i, nid in enumerate(nodes)}

    for e in circuit.elements:
        if e.kind == "V" and e.n_plus == e.n_minus:
            raise SimulationError(f"{e.name}: source terminals on the same net (short)")

    diodes = [e for e in circuit.elements if e.kind == "D"]
    if len(diodes) > MAX_DIODES:
        raise SimulationError(f"too many diodes for PWL enumeration ({len(diodes)})")

    def volts(x: npt.NDArray[np.float64], net: str) -> float:
        i = idx.get(net)
        return 0.0 if i is None else float(x[i])

    # Try states with fewer diodes ON first, then more; first consistent state wins.
    states = sorted(itertools.product([False, True], repeat=len(diodes)), key=sum)
    last_err: SimulationError | None = None
    for combo in states:
        on = {d.name: s for d, s in zip(diodes, combo, strict=True)}
        try:
            x, src_i = _solve_state(circuit, idx, on)
        except SimulationError as exc:
            last_err = exc
            continue
        consistent = True
        d_i: dict[str, float] = {}
        for d in diodes:
            vak = volts(x, d.n_plus) - volts(x, d.n_minus)
            if on[d.name]:
                i_d = (vak - d.vf) / d.rs
                if i_d < -_EPS_I:
                    consistent = False
                    break
                d_i[d.name] = i_d
            else:
                if vak > d.vf + _EPS_V:
                    consistent = False
                    break
                d_i[d.name] = 0.0
        if not consistent:
            continue
        node_v = {nid: volts(x, nid) for nid in circuit.nets}
        branch_i: dict[str, float] = dict(src_i)
        branch_i.update(d_i)
        for e in circuit.elements:
            if e.kind == "R":
                branch_i[e.name] = (node_v[e.n_plus] - node_v[e.n_minus]) / e.value
        for cid in circuit.open_components:
            branch_i.setdefault(cid, 0.0)
        return SimResult(
            ok=True,
            engine="mna",
            node_v=node_v,
            branch_i=branch_i,
            placeholder_values=list(circuit.placeholders),
            nominal_values=list(circuit.nominal),
        )
    raise last_err or SimulationError("no self-consistent diode state found")


def simulate_mna(netlist: Netlist) -> SimResult:
    try:
        return solve(lower(netlist))
    except SimulationError as exc:
        return SimResult(ok=False, engine="mna", error=str(exc))
