"""C3: the real simulator and the pure-Python fallback must lead to the same verdicts.

Skipped where ngspice is not installed (it is in CI and in the API container).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.schemas import Netlist
from app.sim import run_checks, simulate
from app.sim.spice import ngspice_bin

from tests.sim.golden_decks import GOLDEN, deck

pytestmark = pytest.mark.skipif(ngspice_bin() is None, reason="ngspice not installed")
DCS = Path(__file__).parents[2] / "eval" / "datasets" / "dcs"
CASES = [f"golden:{n}" for n in sorted(GOLDEN)] + sorted(
    p.parent.name for p in DCS.glob("*/netlist.json")
)


def _load(case: str) -> Netlist:
    if case.startswith("golden:"):
        return deck(case.removeprefix("golden:"))
    return Netlist.model_validate_json((DCS / case / "netlist.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES)
def test_same_verdict_and_numbers(case: str) -> None:
    nl = _load(case)
    mna, spice = simulate(nl, engine="mna"), simulate(nl, engine="ngspice")
    if not mna.ok:
        assert not spice.ok  # e.g. a shorted source: neither may invent a result
        return
    assert spice.ok, spice.error
    # The fallback draws a diode as fixed Vf + Rs, ngspice as a curve. Measured on these cases
    # (2026-12-12): at most 2.7% apart below 0.3 A, and 8.9% above it, where an LED has no
    # resistor and the only question is "far too much".
    for cid, i in mna.branch_i.items():
        tol = 0.03 if abs(i) < 0.3 else 0.10
        assert spice.branch_i[cid] == pytest.approx(i, rel=tol, abs=2e-5), cid
    verdicts = [[(v.check_id, v.components) for v in run_checks(nl, s)] for s in (mna, spice)]
    assert verdicts[0] == verdicts[1]
