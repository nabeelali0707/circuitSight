"""Parse student claims and compare them with the simulation (docs/06 §5, checks K01-K03).

Grammar first; the LLM fallback (strict schema) lives in app.llm and only runs when this
grammar returns an unparsed Claim.
"""

from __future__ import annotations

import re

from app.config import components_cfg
from app.schemas import DIODE_KINDS, KIND_ROLES, SOURCE_KINDS, Claim, Netlist, SimResult, Violation
from app.sim.checks.base import CheckContext, make, r3
from app.sim.spice import simulate
from app.sim.values import ValueParseError, parse_value

_NUM = r"(?P<val>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s*(?:[pnuµmkKM]?\s*(?:V|v|A|a|volts?|amps?)?))"
_TGT = r"(?P<tgt>[A-Za-z_][A-Za-z0-9_]*)"

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # V(R2)=4V  I(D1) = 20mA  V(out)=3
    ("func", re.compile(rf"^\s*(?P<q>[VvIi])\s*\(\s*{_TGT}\s*\)\s*(?:=|is)\s*{_NUM}\s*$")),
    # V_R2 = 4V, Vout = 3, I_R1=2mA
    ("sub", re.compile(rf"^\s*(?P<q>[VvIi])_?{_TGT}\s*(?:=|is)\s*{_NUM}\s*$")),
    # voltage across R2 is 4 V / the voltage at out = 3V
    (
        "words",
        re.compile(
            rf"^\s*(?:the\s+)?(?P<q>voltage|current|p\.?d\.?)\s+(?:across|through|at|in|of)\s+"
            rf"(?:the\s+)?{_TGT}\s*(?:=|is|will be|equals)\s*{_NUM}\s*$",
            re.I,
        ),
    ),
    # I = 20mA  /  V = 3 V (no target)
    ("bare", re.compile(rf"^\s*(?P<q>[VvIi])\s*=\s*{_NUM}\s*$")),
]
_STATE = re.compile(
    rf"^\s*(?:the\s+)?{_TGT}\s+(?:is|will be|will|stays|turns)\s+"
    r"(?P<state>on|off|lit|light|lights up|glow|glows|not lit|dark)\s*\.?\s*$",
    re.I,
)
_ON_WORDS = {"on", "lit", "light", "lights up", "glow", "glows"}


def _quantity(q: str) -> str:
    q = q.lower().replace(".", "")
    return "voltage" if q in ("v", "voltage", "pd") else "current"


def parse_claim(raw: str) -> Claim:
    text = raw.strip()
    m = _STATE.match(text)
    if m:
        state = "on" if m.group("state").lower() in _ON_WORDS else "off"
        return Claim(
            raw=raw,
            target=f"{m.group('tgt')}.state",
            quantity="state",
            state=state,
            parsed_by="grammar",
        )
    for kind, pat in _PATTERNS:
        m = pat.match(text)
        if not m:
            continue
        quantity = _quantity(m.group("q"))
        try:
            pv = parse_value(m.group("val"))
        except ValueParseError:
            continue
        unit = pv.unit or ("V" if quantity == "voltage" else "A")
        if (quantity == "voltage" and unit != "V") or (quantity == "current" and unit != "A"):
            continue
        tgt = None if kind == "bare" else m.group("tgt")
        letter = "V" if quantity == "voltage" else "I"
        return Claim(
            raw=raw,
            target=f"{letter}({tgt})" if tgt else None,
            quantity=quantity,
            value_si=pv.value,
            unit=unit,
            parsed_by="grammar",
        )
    return Claim(raw=raw, parsed_by="none")


def parse_claims(raws: list[str]) -> list[Claim]:
    return [parse_claim(r) for r in raws if r and r.strip()]


# ---------------------------------------------------------------- target resolution
def _resolve_component(name: str, netlist: Netlist) -> str | None:
    ids = {c.id.upper(): c.id for c in netlist.components}
    if name.upper() in ids:
        return ids[name.upper()]
    alias = name.lower()
    kinds: set[str] = set()
    if alias in ("led", "bulb_led"):
        kinds = {"led"}
    elif alias in ("diode",):
        kinds = set(DIODE_KINDS)
    elif alias in ("battery", "cell", "source", "supply"):
        kinds = set(SOURCE_KINDS)
    elif alias in ("lamp", "bulb"):
        kinds = {"lamp"}
    elif alias in ("resistor",):
        kinds = {"resistor"}
    matches = [c.id for c in netlist.components if c.kind in kinds]
    return matches[0] if len(matches) == 1 else None


def _with_other_lamps(netlist: Netlist, lamps: list[str]) -> SimResult:
    """Simulate again with the unlabelled lamps at twice the assumed resistance."""
    ohm = 2 * float(components_cfg()["lamp"]["default_ohm"])
    comps = [
        c.model_copy(update={"value_si": ohm}) if c.id in lamps else c for c in netlist.components
    ]
    return simulate(netlist.model_copy(update={"components": comps}))


def compare_claims(
    claims: list[Claim],
    netlist: Netlist,
    sim: SimResult | None,
    ctx: CheckContext,
    labels: dict[str, str] | None = None,
) -> list[Violation]:
    """Return K01/K02/K03 violations. Unresolvable claims are skipped (never guessed)."""
    if sim is None or not sim.ok:
        if claims:
            ctx.skipped["K"] = "simulation unavailable"
        return []
    if sim.placeholder_values:
        if claims:
            ctx.skipped["K"] = "missing values: " + ",".join(sim.placeholder_values)
        return []
    labels = {k.lower(): v for k, v in (labels or {}).items()}
    th = ctx.th
    out: list[Violation] = []
    net_ids = {n.id.upper(): n.id for n in netlist.nets}
    sources = [c.id for c in netlist.components if c.kind in SOURCE_KINDS]
    nominal = [c.id for c in netlist.components if c.kind == "lamp" and c.value_si is None]
    alt = _with_other_lamps(netlist, nominal) if nominal and claims else None

    def assumed(now: float, other: float) -> bool:
        """The number rests on our assumed lamp resistance, not on the student's drawing."""
        if abs(now - other) <= 0.01 * max(abs(now), abs(other)):
            return False  # e.g. two equal lamps in series share the voltage at any resistance
        ctx.skipped["K"] = "missing values: " + ",".join(nominal)
        return True

    for cl in claims:
        if cl.parsed_by == "none" or cl.quantity is None:
            continue
        if cl.quantity == "state":
            assert cl.target is not None
            cid = _resolve_component(cl.target.split(".")[0], netlist)
            if cid is None or netlist.component(cid).kind not in DIODE_KINDS | {"lamp"}:
                continue
            i_ma = sim.branch_i.get(cid, 0.0) * 1000
            if netlist.component(cid).kind == "lamp":
                i_ma = abs(i_ma)  # a lamp has no direction; its a/b order is arbitrary
            ion = float(th["led_ion_mA"])
            sim_state = "on" if i_ma >= ion else "off"
            if sim_state != cl.state:
                out.append(
                    make(
                        "K03_CLAIM_STATE",
                        [cid],
                        {
                            "claimed_state": cl.state,
                            "simulated_state": sim_state,
                            "I_D_mA": r3(max(i_ma, 0.0)),
                            "led_ion_mA": ion,
                        },
                    )
                )
            continue

        assert cl.value_si is not None
        name = cl.target[2:-1] if cl.target else None
        comps: list[str] = []
        simulated: float | None = None
        if cl.quantity == "voltage":
            if name is None:
                continue
            net = labels.get(name.lower()) or net_ids.get(name.upper())
            if net is not None:
                simulated = sim.node_v.get(net)
                if alt and simulated is not None and assumed(simulated, alt.node_v.get(net, 0.0)):
                    continue
            else:
                cid = _resolve_component(name, netlist)
                if cid is None:
                    continue
                c = netlist.component(cid)
                roles = KIND_ROLES[c.kind]
                if len(roles) != 2:
                    continue
                n1, n2 = netlist.net_of(c, roles[0]), netlist.net_of(c, roles[1])
                if n1 is None or n2 is None:
                    continue
                simulated = abs(sim.node_v.get(n1, 0.0) - sim.node_v.get(n2, 0.0))
                if alt and assumed(
                    simulated, abs(alt.node_v.get(n1, 0.0) - alt.node_v.get(n2, 0.0))
                ):
                    continue
                comps = [cid]
            if simulated is None:
                continue
            claimed = abs(cl.value_si) if comps else cl.value_si
            tol = max(float(th["claim_rel_tol"]) * abs(simulated), float(th["claim_abs_tol_V"]))
            if abs(claimed - simulated) > tol:
                out.append(
                    make(
                        "K01_CLAIM_VOLTAGE",
                        comps,
                        {
                            "target": cl.target,
                            "claimed_V": r3(claimed),
                            "simulated_V": r3(simulated),
                            "tolerance_V": r3(tol),
                        },
                    )
                )
        else:  # current
            if name is None:
                if len(sources) != 1:
                    continue
                cid = sources[0]
            else:
                cid = _resolve_component(name, netlist)
                if cid is None:
                    continue
            simulated = abs(sim.branch_i.get(cid, 0.0))
            if alt and assumed(simulated, abs(alt.branch_i.get(cid, 0.0))):
                continue
            claimed = abs(cl.value_si)
            tol = max(
                float(th["claim_rel_tol"]) * simulated, float(th["claim_abs_tol_mA"]) / 1000.0
            )
            if abs(claimed - simulated) > tol:
                out.append(
                    make(
                        "K02_CLAIM_CURRENT",
                        [cid],
                        {
                            "target": cl.target or f"I({cid})",
                            "claimed_mA": r3(claimed * 1000),
                            "simulated_mA": r3(simulated * 1000),
                            "tolerance_mA": r3(tol * 1000),
                        },
                    )
                )
    return out
