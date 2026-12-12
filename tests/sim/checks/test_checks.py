import pytest
from app.config import checks_catalogue, skills
from app.llm.verbalizer import extract_numbers, template_message
from app.schemas import Claim
from app.sim import run_checks, simulate
from app.sim.builder import build
from app.sim.checks import REGISTRY, CheckContext
from app.sim.claims import compare_claims, parse_claim

from tests.sim.golden_decks import GOLDEN, deck


@pytest.fixture(autouse=True)
def _force_mna(monkeypatch: pytest.MonkeyPatch) -> None:
    # Golden expectations must hold for the MNA engine regardless of the host.
    monkeypatch.setenv("NGSPICE_BIN", "no-ngspice-here")


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_golden_decks(name: str) -> None:
    nl = deck(name)
    sim = simulate(nl)
    found = {v.check_id for v in run_checks(nl, sim)}
    assert found == GOLDEN[name][1], (name, found)


def test_catalogue_consistent_with_registry_and_skills() -> None:
    cat = checks_catalogue()
    sk = skills()
    for cid in REGISTRY:
        assert cid in cat
    for cid, meta in cat.items():
        assert meta["skill"] in sk, cid
        for s in meta.get("suppresses", []):
            assert s in cat, (cid, s)


def test_c04_evidence_is_counterfactual() -> None:
    nl = deck("led_reversed")
    v = run_checks(nl, simulate(nl))[0]
    assert v.id == "V-001"
    assert v.components == ["D1"]
    ev = v.evidence
    assert ev["I_D_as_drawn_mA"] == 0.0
    assert ev["V_AK_as_drawn_V"] < 0
    assert ev["I_D_if_flipped_mA"] == pytest.approx(14.7, abs=0.1)  # (9-2)/(470+5)
    assert ev["anode_net"] == "N0" and ev["cathode_net"] == "N2"


def test_c05_evidence() -> None:
    nl = deck("led_no_resistor")
    (v,) = run_checks(nl, simulate(nl))
    assert v.evidence["I_D_mA"] > 30
    assert v.evidence["led_imax_mA"] == 30


def test_missing_values_skip_numeric_checks() -> None:
    nl = deck("led_reversed")
    nl.component("V1").value_si = None
    ctx = CheckContext()
    vs = run_checks(nl, simulate(nl), ctx=ctx)
    assert "C04_LED_REVERSED" in ctx.skipped
    assert all(v.check_id != "C04_LED_REVERSED" for v in vs)


def test_c09_only_when_confirmed() -> None:
    from app.sim.builder import build

    nl = build(
        [
            ("V1", "battery", 9, "N1", "N0"),
            ("R1", "resistor", 100, "N1", None),
            ("R2", "resistor", 100, "N1", "N0"),
            ("G1", "ground", None, "N0"),
        ]
    )
    assert all(v.check_id != "C09_DANGLING_TERMINAL" for v in run_checks(nl, simulate(nl)))
    ctx = CheckContext(confirmed_dangling=["R1.b"])
    ids = {v.check_id for v in run_checks(nl, simulate(nl), ctx=ctx)}
    assert "C09_DANGLING_TERMINAL" in ids


def test_no_check_crashes_without_sim() -> None:
    for name in GOLDEN:
        run_checks(deck(name), None)


# ------------------------------------------------------------------ claims
@pytest.mark.parametrize(
    ("raw", "target", "quantity", "value"),
    [
        ("V(R2)=4V", "V(R2)", "voltage", 4.0),
        ("V(R2) = 4 V", "V(R2)", "voltage", 4.0),
        ("voltage across R2 is 4 V", "V(R2)", "voltage", 4.0),
        ("I = 20mA", None, "current", 0.02),
        ("current through R1 = 0.02 A", "I(R1)", "current", 0.02),
        ("Vout = 3", "V(out)", "voltage", 3.0),
        ("V_out = 3 V", "V(out)", "voltage", 3.0),
        ("I(D1)=14.7mA", "I(D1)", "current", 0.0147),
    ],
)
def test_parse_claim_grammar(raw: str, target: str | None, quantity: str, value: float) -> None:
    c = parse_claim(raw)
    assert c.parsed_by == "grammar"
    assert c.target == target and c.quantity == quantity
    assert c.value_si == pytest.approx(value)


def test_parse_claim_state_and_unparsed() -> None:
    c = parse_claim("LED is on")
    assert c.quantity == "state" and c.state == "on" and c.target == "LED.state"
    assert parse_claim("the LED is not lit").state == "off"
    assert parse_claim("it works because physics").parsed_by == "none"
    assert parse_claim("V(R2) = 4 A").parsed_by == "none"  # wrong unit for voltage


def _claims(*raws: str) -> list[Claim]:
    return [parse_claim(r) for r in raws]


def test_k01_voltage_claims() -> None:
    nl = deck("divider")  # V(N2) = 6 V, V across R2 = 6 V, across R1 = 3 V
    sim = simulate(nl)
    ctx = CheckContext()
    assert compare_claims(_claims("V(R2)=6V", "V(R1) = 3.1V"), nl, sim, ctx) == []
    (v,) = compare_claims(_claims("V(R2)=4V"), nl, sim, ctx)
    assert v.check_id == "K01_CLAIM_VOLTAGE"
    assert v.evidence["claimed_V"] == 4.0 and v.evidence["simulated_V"] == 6.0
    (v2,) = compare_claims(_claims("Vout = 3"), nl, sim, ctx, labels={"out": "N2"})
    assert v2.evidence["simulated_V"] == 6.0
    # unresolvable label -> skipped, never guessed
    assert compare_claims(_claims("Vout = 3"), nl, sim, ctx) == []


def test_k02_current_claims() -> None:
    nl = deck("divider")  # 3 mA
    sim = simulate(nl)
    ctx = CheckContext()
    assert compare_claims(_claims("I = 3mA", "I(R1)=3.5mA"), nl, sim, ctx) == []  # 1 mA abs tol
    (v,) = compare_claims(_claims("current through R1 = 0.02 A"), nl, sim, ctx)
    assert v.check_id == "K02_CLAIM_CURRENT"
    assert v.evidence["claimed_mA"] == 20.0 and v.evidence["simulated_mA"] == 3.0


def test_k03_state_claims() -> None:
    nl = deck("led_reversed")
    sim = simulate(nl)
    vs = run_checks(nl, sim, _claims("LED is on"))
    ids = [v.check_id for v in vs]
    assert ids == ["C04_LED_REVERSED", "K03_CLAIM_STATE"]
    k3 = vs[1]
    assert k3.evidence["claimed_state"] == "on" and k3.evidence["simulated_state"] == "off"


@pytest.mark.parametrize(
    "specs",
    [
        # unread battery value: the LED must still be able to conduct
        [
            ("V1", "battery", None, "N1", "N0"),
            ("R1", "resistor", None, "N1", "N2"),
            ("D1", "led", None, "N2", "N0"),
        ],
        # series RC: no DC current, but the path is complete
        [
            ("V1", "battery", 9, "N1", "N0"),
            ("R1", "resistor", 100, "N1", "N2"),
            ("C1", "capacitor", None, "N2", "N0"),
        ],
    ],
)
def test_no_false_open_circuit(specs) -> None:
    nl = build(specs)
    assert "C06_OPEN_CIRCUIT" not in {v.check_id for v in run_checks(nl, simulate(nl))}


def test_lamp_claims() -> None:
    # lamp drawn "backwards" (b at the +): it still glows, so "bulb is on" is right
    nl = build([("V1", "battery", 9, "N1", "N0"), ("LMP1", "lamp", None, "N0", "N1")])
    ctx = CheckContext()
    claims = [parse_claim("bulb is on"), parse_claim("I = 20 mA")]
    assert claims[0].state == "on"
    # no resistance on the drawing: the current is our assumption, never a student error
    assert compare_claims(claims, nl, simulate(nl), ctx) == []
    assert "LMP1" in ctx.skipped["K"]


def test_assumed_lamp_resistance_never_gives_a_number() -> None:
    nl = build([("V1", "battery", 9, "N1", "N0"), ("LMP1", "lamp", None, "N1", "N0")])
    (v,) = compare_claims([parse_claim("LMP1 is off")], nl, simulate(nl), CheckContext())
    assert v.evidence["simulated_state"] == "on" and "I_D_mA" not in v.evidence
    assert not extract_numbers(template_message(v).explanation)

    # LED in series with an unlabelled lamp: too much current only under our assumption
    led = [("V1", "battery", 9, "N1", "N0"), ("LMP1", "lamp", None, "N1", "N2")]
    nl = build([*led, ("D1", "led", None, "N2", "N0")])
    ctx = CheckContext()
    assert "C05_NO_CURRENT_LIMIT" not in {x.check_id for x in run_checks(nl, simulate(nl), ctx=ctx)}
    assert "LMP1" in ctx.skipped["C05_NO_CURRENT_LIMIT"]

    nl = build([*led, ("D1", "led", None, "N0", "N2")])  # reversed: certain at any resistance
    (v,) = [x for x in run_checks(nl, simulate(nl)) if x.check_id == "C04_LED_REVERSED"]
    assert not extract_numbers(template_message(v).explanation)
