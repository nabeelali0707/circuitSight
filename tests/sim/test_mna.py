import pytest
from app.sim.builder import build
from app.sim.edits import Edit, EditError, apply_edit, delta
from app.sim.elements import lower
from app.sim.mna import simulate_mna
from app.sim.spice import parse_output, simulate, write_deck
from hypothesis import given, settings
from hypothesis import strategies as st


def divider(r1: float = 1000, r2: float = 2000, v: float = 9):
    return build(
        [
            ("V1", "battery", v, "N1", "N0"),
            ("R1", "resistor", r1, "N1", "N2"),
            ("R2", "resistor", r2, "N2", "N0"),
            ("G1", "ground", None, "N0"),
        ]
    )


def test_voltage_divider() -> None:
    res = simulate_mna(divider())
    assert res.ok and res.engine == "mna"
    assert res.node_v["N0"] == 0.0
    assert res.node_v["N1"] == pytest.approx(9.0)
    assert res.node_v["N2"] == pytest.approx(6.0)
    assert res.branch_i["R1"] == pytest.approx(0.003)
    assert res.branch_i["V1"] == pytest.approx(0.003)  # delivered out of +


def test_led_forward_and_reverse() -> None:
    fwd = build(
        [
            ("V1", "battery", 9, "N1", "N0"),
            ("R1", "resistor", 470, "N1", "N2"),
            ("D1", "led", None, "N2", "N0"),
        ]
    )
    res = simulate_mna(fwd)
    assert res.ok
    i_d = res.branch_i["D1"]
    assert i_d == pytest.approx((9 - 2.0) / (470 + 5), rel=1e-6)

    rev = apply_edit(fwd, Edit(op="flip", component="D1"))
    res2 = simulate_mna(rev)
    assert res2.ok
    assert res2.branch_i["D1"] == pytest.approx(0.0)
    assert res2.node_v["N2"] == pytest.approx(9.0, rel=1e-3)  # no drop across R1


def test_flip_twice_is_identity() -> None:
    nl = divider()
    nl2 = apply_edit(
        apply_edit(nl, Edit(op="flip", component="V1")), Edit(op="flip", component="V1")
    )
    assert simulate_mna(nl).node_v == pytest.approx(simulate_mna(nl2).node_v)


def test_open_switch_no_current() -> None:
    nl = build(
        [
            ("V1", "battery", 6, "N1", "N0"),
            ("S1", "switch_open", None, "N1", "N2"),
            ("LMP1", "lamp", None, "N2", "N0"),
        ]
    )
    res = simulate_mna(nl)
    assert res.ok
    assert res.branch_i["V1"] == pytest.approx(0.0, abs=1e-9)
    assert res.branch_i["S1"] == 0.0
    closed = apply_edit(nl, Edit(op="toggle_switch", component="S1"))
    res2 = simulate_mna(closed)
    assert res2.branch_i["LMP1"] == pytest.approx(6 / (100 + 0.001), rel=1e-6)


def test_shorted_source_fails_cleanly() -> None:
    nl = build([("V1", "battery", 9, "N1", "N1"), ("R1", "resistor", 10, "N1", "N1")])
    res = simulate_mna(nl)
    assert not res.ok
    assert "short" in (res.error or "")


def test_placeholder_values_recorded() -> None:
    nl = build([("V1", "battery", None, "N1", "N0"), ("R1", "resistor", None, "N1", "N0")])
    res = simulate_mna(nl)
    assert res.ok
    assert set(res.placeholder_values) == {"V1", "R1"}


def test_simulate_falls_back_to_mna_without_ngspice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NGSPICE_BIN", "definitely-not-ngspice")
    res = simulate(divider())
    assert res.ok and res.engine == "mna"
    assert res.deck and "\nop\n" in res.deck  # .control block runs op
    forced = simulate(divider(), engine="ngspice")
    assert not forced.ok


def test_edit_errors() -> None:
    nl = divider()
    with pytest.raises(EditError):
        apply_edit(nl, Edit(op="flip", component="X9"))
    with pytest.raises(EditError):
        apply_edit(nl, Edit(op="set_value", component="R1", value=-1))
    with pytest.raises(EditError):
        apply_edit(nl, Edit(op="toggle_switch", component="R1"))


def test_remove_and_set_value_and_delta() -> None:
    nl = divider()
    before = simulate_mna(nl)
    after = simulate_mna(apply_edit(nl, Edit(op="set_value", component="R2", value=1000)))
    assert after.node_v["N2"] == pytest.approx(4.5)
    d = delta(before, after)
    assert d["node_v"]["N2"] == pytest.approx(-1.5)
    removed = apply_edit(nl, Edit(op="remove", component="R2"))
    assert all(c.id != "R2" for c in removed.components)
    assert simulate_mna(removed).branch_i["V1"] == pytest.approx(0.0, abs=1e-6)


def test_deck_writer_and_parser() -> None:
    nl = build(
        [
            ("V1", "battery", 9, "N1", "N0"),
            ("LMP1", "lamp", None, "N1", "N2"),
            ("D1", "led", None, "N2", "N0"),
            ("G1", "ground", None, "N0"),
        ]
    )
    deck = write_deck(lower(nl))
    assert "V1 N1 0 DC 9" in deck
    assert "RLMP1 N1 N2 100" in deck
    assert "D1 N2 0 LED_GENERIC" in deck
    assert ".model LED_GENERIC D(" in deck
    assert "v1#branch" in deck and "@d1[id]" in deck

    log = """
Circuit: * circuitsight
v(n1) = 9.000000e+00
v(n2) = 2.100000e+00
v1#branch = -6.90000e-02
@rlmp1[i] = 6.900000e-02
@d1[id] = 6.900000e-02
"""
    vals = parse_output(log)
    assert vals["v(n1)"] == 9.0
    assert vals["v1#branch"] == pytest.approx(-0.069)


# ---- property tests: random resistor ladders ----
@settings(max_examples=40, deadline=None)
@given(
    rs=st.lists(st.floats(min_value=1.0, max_value=1e5), min_size=2, max_size=8),
    v=st.floats(min_value=0.5, max_value=24.0),
    k=st.floats(min_value=0.1, max_value=10.0),
)
def test_scaling_all_r_scales_currents(rs: list[float], v: float, k: float) -> None:
    specs = [("V1", "battery", v, "N1", "N0")]
    for i, r in enumerate(rs):
        specs.append(
            (f"R{i + 1}", "resistor", r, f"N{i + 1}", f"N{i + 2}" if i < len(rs) - 1 else "N0")
        )
    nl = build(specs)
    scaled = build([(s[0], s[1], s[2] * k if s[1] == "resistor" else s[2], *s[3:]) for s in specs])
    a, b = simulate_mna(nl), simulate_mna(scaled)
    assert a.ok and b.ok
    assert b.branch_i["V1"] == pytest.approx(a.branch_i["V1"] / k, rel=1e-4)  # gmin shunt
    # series ladder: I = V / sum(R)
    assert a.branch_i["V1"] == pytest.approx(v / sum(rs), rel=1e-4)
