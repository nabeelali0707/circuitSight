"""Lower a Netlist into simulator-neutral circuit elements (shared by MNA and the SPICE deck).

Rules (docs/06 §1):
- closed switch -> small resistor; open switch and capacitor -> open (omitted)
- lamp -> resistor with nominal value from config/components.yaml
- missing values get a placeholder (sources: config; resistors: 1 ohm) ONLY so that
  sign/existence questions can be answered;
  those components are listed in `placeholders` and numeric checks must skip them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.config import components_cfg, thresholds
from app.schemas import Netlist

ElementKind = Literal["R", "V", "D"]


class SimulationError(RuntimeError):
    """Domain error for anything that prevents a DC solution."""


@dataclass(frozen=True)
class Element:
    name: str  # component id
    kind: ElementKind
    n_plus: str  # a / anode / pos net
    n_minus: str  # b / cathode / neg net
    value: float = 0.0  # ohms (R) or volts (V)
    model: str = ""  # diode model name (D)
    vf: float = 0.0
    rs: float = 1.0


@dataclass
class Circuit:
    elements: list[Element]
    nets: list[str]
    ground: str
    placeholders: list[str] = field(default_factory=list)
    nominal: list[str] = field(default_factory=list)  # lamps at the assumed resistance
    open_components: list[str] = field(default_factory=list)  # present but carry no DC current


def choose_ground(netlist: Netlist) -> str:
    net_ids = [n.id for n in netlist.nets]
    for n in netlist.nets:
        if n.is_ground:
            return n.id
    if netlist.ground_net and netlist.ground_net in net_ids:
        return netlist.ground_net
    for c in netlist.components:
        if c.kind in ("battery", "dc_source"):
            neg = netlist.net_of(c, "neg")
            if neg is not None:
                return neg
    if not net_ids:
        raise SimulationError("netlist has no nets")
    return net_ids[0]


def lower(netlist: Netlist) -> Circuit:
    cfg = components_cfg()
    th = thresholds()
    models = cfg["diode_models"]
    elements: list[Element] = []
    placeholders: list[str] = []
    nominal: list[str] = []
    open_components: list[str] = []
    tnet = netlist.terminal_net()

    def nets_for(cid: str, roles: tuple[str, str]) -> tuple[str, str] | None:
        comp = netlist.component(cid)
        out = []
        for r in roles:
            t = comp.terminal(r)
            if t is None or t.id not in tnet:
                return None
            out.append(tnet[t.id])
        return out[0], out[1]

    for c in netlist.components:
        k = c.kind
        if k in ("ground", "junction"):
            continue
        if k in ("capacitor", "switch_open"):
            open_components.append(c.id)
            continue
        if k in ("led", "diode"):
            pair = nets_for(c.id, ("anode", "cathode"))
            if pair is None:
                open_components.append(c.id)
                continue
            mname = "LED_GENERIC" if k == "led" else "DGEN"
            m = models[mname]
            elements.append(
                Element(
                    c.id, "D", pair[0], pair[1], model=mname, vf=float(m["vf"]), rs=float(m["rs"])
                )
            )
            continue
        if k in ("battery", "dc_source"):
            pair = nets_for(c.id, ("pos", "neg"))
            if pair is None:
                open_components.append(c.id)
                continue
            v = c.value_si
            if v is None:
                v = float(cfg["source"]["placeholder_v"])
                placeholders.append(c.id)
            elements.append(Element(c.id, "V", pair[0], pair[1], value=float(v)))
            continue
        # two-terminal resistive parts
        pair = nets_for(c.id, ("a", "b"))
        if pair is None:
            open_components.append(c.id)
            continue
        if k == "switch_closed":
            r = float(th["closed_switch_ohm"])
        elif k == "lamp":
            r = c.value_si if c.value_si is not None else float(cfg["lamp"]["default_ohm"])
            if c.value_si is None:
                nominal.append(c.id)
        else:  # resistor
            if c.value_si is None:
                r = 1.0
                placeholders.append(c.id)
            else:
                r = c.value_si
        if r <= 0:
            raise SimulationError(f"{c.id}: resistance must be positive")
        elements.append(Element(c.id, "R", pair[0], pair[1], value=float(r)))

    return Circuit(
        elements=elements,
        nets=[n.id for n in netlist.nets],
        ground=choose_ground(netlist),
        placeholders=placeholders,
        nominal=nominal,
        open_components=open_components,
    )
