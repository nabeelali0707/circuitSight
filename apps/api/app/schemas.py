"""Core typed models shared by perception, simulation, LLM layer, graph, API and MCP.

Spec: docs/04-langgraph-orchestration.md §2 and docs/09-data-model-and-api.md §1.
Domain types live here (not in graph/state.py) so that `app.sim` and the MCP servers can
import them without pulling in LangGraph.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 in warped-image pixels

ComponentKind = Literal[
    "resistor",
    "dc_source",
    "battery",
    "led",
    "diode",
    "switch_open",
    "switch_closed",
    "lamp",
    "capacitor",
    "ground",
    "junction",
]

TerminalRole = Literal["a", "b", "anode", "cathode", "pos", "neg", "gnd"]

#: Terminal roles each component kind must expose (first = "from" side for current sign).
KIND_ROLES: dict[str, tuple[str, ...]] = {
    "resistor": ("a", "b"),
    "lamp": ("a", "b"),
    "switch_open": ("a", "b"),
    "switch_closed": ("a", "b"),
    "capacitor": ("a", "b"),
    "led": ("anode", "cathode"),
    "diode": ("anode", "cathode"),
    "battery": ("pos", "neg"),
    "dc_source": ("pos", "neg"),
    "ground": ("gnd",),
    "junction": (),
}

SOURCE_KINDS = frozenset({"battery", "dc_source"})
DIODE_KINDS = frozenset({"led", "diode"})
LOAD_KINDS = frozenset({"resistor", "lamp", "led", "diode", "capacitor"})


class Terminal(BaseModel):
    id: str  # e.g. "R1.a"
    xy: tuple[float, float] = (0.0, 0.0)
    role: TerminalRole


class Component(BaseModel):
    id: str  # "R1", "D1", "V1", ...
    kind: ComponentKind
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)
    det_conf: float = 1.0
    axis: Literal["horizontal", "vertical"] | None = None
    polarity: Literal["a_to_b", "b_to_a", "n/a", "unknown"] = "n/a"
    polarity_conf: float = 1.0
    polarized: bool = False  # polarized capacitor (roles a=+, b=-)
    value_text: str | None = None  # raw, e.g. "4k7"
    value_si: float | None = None  # parsed, e.g. 4700.0
    value_nominal: bool = False  # value came from a default (e.g. lamp), not the drawing
    terminals: list[Terminal] = Field(default_factory=list)

    def terminal(self, role: str) -> Terminal | None:
        return next((t for t in self.terminals if t.role == role), None)


class Net(BaseModel):
    id: str  # "N0" is ground
    terminals: list[str]  # Terminal ids
    is_ground: bool = False


class Ambiguity(BaseModel):
    id: str
    kind: Literal[
        "junction_vs_crossover", "polarity", "dangling_wire", "component_class", "value_unreadable"
    ]
    region: BBox
    question: str
    options: list[str]
    impact: float  # 0..1, how much the verdict depends on it
    component: str | None = None
    terminals: list[str] = Field(default_factory=list)  # terminals involved
    # option -> list of terminal-id groups to merge if that option is chosen (junctions)
    merges: dict[str, list[list[str]]] = Field(default_factory=dict)


class Violation(BaseModel):
    id: str  # "V-001"
    check_id: str  # "C04_LED_REVERSED"
    severity: Literal["error", "warning", "info"]
    skill: str
    components: list[str]
    nets: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    source: Literal["structural", "simulation", "claim"]


class Claim(BaseModel):
    raw: str
    target: str | None = None  # "V(R2)", "I(D1)", "D1.state", "V(out)"
    quantity: Literal["voltage", "current", "state"] | None = None
    value_si: float | None = None
    unit: str | None = None
    state: Literal["on", "off"] | None = None
    parsed_by: Literal["grammar", "llm", "none"] = "none"


class SimResult(BaseModel):
    ok: bool
    engine: Literal["ngspice", "mna", "none"]
    node_v: dict[str, float] = Field(default_factory=dict)
    # Current sign: + = a->b / anode->cathode through the part; for sources + = delivered
    # out of the pos terminal into the circuit (normal battery operation).
    branch_i: dict[str, float] = Field(default_factory=dict)
    deck: str | None = None
    error: str | None = None
    nominal_values: list[str] = Field(
        default_factory=list, description="Lamps simulated at the assumed resistance"
    )
    placeholder_values: list[str] = Field(
        default_factory=list
    )  # components simulated w/o a real value


class Netlist(BaseModel):
    components: list[Component]
    nets: list[Net]
    ground_net: str | None = "N0"
    version: str = "1"

    def component(self, cid: str) -> Component:
        for c in self.components:
            if c.id == cid:
                return c
        raise KeyError(cid)

    def terminal_net(self) -> dict[str, str]:
        """Map terminal id -> net id."""
        return {t: n.id for n in self.nets for t in n.terminals}

    def net_of(self, comp: Component, role: str) -> str | None:
        term = comp.terminal(role)
        if term is None:
            return None
        return self.terminal_net().get(term.id)


class FeedbackMessage(BaseModel):
    violation_id: str
    title: str
    explanation: str
    concept: str
    numbers_used: list[str] = Field(default_factory=list)
    source: Literal["llm", "template"] = "llm"


class FeedbackBundle(BaseModel):
    messages: list[FeedbackMessage]
    overall: str = ""


AnalysisStatus = Literal[
    "running", "complete", "needs_retake", "needs_confirmation", "abstained", "error"
]


class AnalysisResult(BaseModel):
    submission_id: str
    status: AnalysisStatus
    image_uri: str
    warped_uri: str | None = None
    overlay: list[dict[str, Any]] = Field(default_factory=list)
    netlist: Netlist | None = None
    sim: SimResult | None = None
    violations: list[Violation] = Field(default_factory=list)
    messages: list[FeedbackMessage] = Field(default_factory=list)
    abstain_reason: str | None = None
    ambiguities: list[Ambiguity] = Field(default_factory=list)
    timings_ms: dict[str, int] = Field(default_factory=dict)
    cost_usd: float = 0.0
    versions: dict[str, str] = Field(default_factory=dict)
    # redraws: compared with the parent submission (docs/07 §3, docs/10 diff banner)
    parent_submission_id: str | None = None
    redraw_diff: RedrawDiff | None = None


class DiffItem(BaseModel):
    check_id: str
    components: list[str]
    violation_id: str  # id in the submission it comes from (parent for "resolved")


class RedrawDiff(BaseModel):
    resolved: list[DiffItem] = Field(default_factory=list)
    persisting: list[DiffItem] = Field(default_factory=list)
    new: list[DiffItem] = Field(default_factory=list)


def make_two_terminal(
    cid: str, kind: ComponentKind, value: float | None = None, **kw: Any
) -> Component:
    """Convenience constructor used by tests, MCP clients and the netlist builder."""
    roles = KIND_ROLES[kind]
    return Component(
        id=cid,
        kind=kind,
        value_si=value,
        terminals=[Terminal(id=f"{cid}.{r}", role=r) for r in roles],
        **kw,
    )
