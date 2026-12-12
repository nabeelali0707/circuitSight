# 04 — LangGraph Orchestration

## 1. Graphs
There are two graphs that share one checkpointer. Both use `thread_id = submission_id` for their state.
1. **`analysis_graph`:** image → verified result (with optional human-in-the-loop).
2. **`tutor_graph`:** a turn-based Socratic loop over an existing result, which can trigger a redraw re-analysis.

You can also compose them as one graph with a `mode` field. Two graphs keep tracing and evaluation cleaner, so start that way.

## 2. State schema (`apps/api/app/graph/state.py`)
```python
from typing import Literal, Annotated
from pydantic import BaseModel, Field
import operator

BBox = tuple[float, float, float, float]  # x1,y1,x2,y2 in warped-image pixels

class Terminal(BaseModel):
    id: str                      # e.g. "R1.a"
    xy: tuple[float, float]
    role: Literal["a","b","anode","cathode","pos","neg","gnd"]

class Component(BaseModel):
    id: str                      # "R1", "D1", "V1", ...
    kind: Literal["resistor","dc_source","battery","led","diode","switch_open",
                  "switch_closed","lamp","capacitor","ground","junction"]
    bbox: BBox
    det_conf: float
    axis: Literal["horizontal","vertical"] | None = None
    polarity: Literal["a_to_b","b_to_a","n/a","unknown"] = "n/a"
    polarity_conf: float = 1.0
    value_text: str | None = None     # raw, e.g. "4k7"
    value_si: float | None = None     # parsed, e.g. 4700.0
    terminals: list[Terminal] = []

class Net(BaseModel):
    id: str                      # "N0" is ground
    terminals: list[str]         # Terminal ids
    is_ground: bool = False

class Ambiguity(BaseModel):
    id: str
    kind: Literal["junction_vs_crossover","polarity","dangling_wire",
                  "component_class","value_unreadable"]
    region: BBox
    question: str
    options: list[str]
    impact: float                # 0..1, how much the verdict depends on it

class Violation(BaseModel):
    id: str                      # "V-001"
    check_id: str                # "C04_LED_REVERSED"
    severity: Literal["error","warning","info"]
    skill: str                   # mastery skill key, e.g. "diode_polarity"
    components: list[str]
    nets: list[str]
    evidence: dict               # numbers + facts the verbalizer may use
    source: Literal["structural","simulation","claim"]

class Claim(BaseModel):
    raw: str
    target: str | None = None    # "V(R2)", "I(D1)", "D1.state"
    value_si: float | None = None
    unit: str | None = None

class SimResult(BaseModel):
    ok: bool
    engine: Literal["ngspice","mna","none"]
    node_v: dict[str, float] = {}
    branch_i: dict[str, float] = {}  # by component id, positive = a→b / anode→cathode
    deck: str | None = None
    error: str | None = None

class AnalysisState(BaseModel):
    submission_id: str
    student_id: str
    image_uri: str
    claims_raw: list[str] = []
    # perception
    quality: dict = {}
    warped_uri: str | None = None
    components: list[Component] = []
    nets: list[Net] = []
    ambiguities: list[Ambiguity] = []
    confirmations: dict[str, str] = {}      # ambiguity_id -> chosen option
    # verification
    claims: list[Claim] = []
    sim: SimResult | None = None
    violations: list[Violation] = []
    # language
    messages: list[dict] = []               # validated verbalizer output
    status: Literal["running","needs_retake","needs_confirmation",
                    "abstained","complete","error"] = "running"
    abstain_reason: str | None = None
    events: Annotated[list[dict], operator.add] = []   # appended per node for SSE
    versions: dict[str, str] = {}           # model / prompt / check versions
```

## 3. Nodes (analysis_graph)
| Node | Input → Output | Notes |
|---|---|---|
| `ingest` | image_uri → normalized image, EXIF stripped | Resize longest side to 1600 px (tunable) |
| `quality_gate` | image → `quality{blur, brightness, page_found}` | Laplacian variance, mean intensity, page quad found. Fail → `needs_retake` |
| `detect` | warped image → `components` (no polarity yet) | ONNX YOLO26n; class map; per-class thresholds from `config/thresholds.yaml` |
| `polarity` | components + crops → polarity, polarity_conf | Geometry votes + VLM crop votes (see [05](05-perception-pipeline.md)). Low agreement → `Ambiguity(kind="polarity")` |
| `wires` | binarized image + component masks → wire graph, junction decisions | Ambiguous crossings → `Ambiguity(kind="junction_vs_crossover")` |
| `netlist` | wire graph + terminals → `nets` | Union-find; ground selection; value parsing |
| `validate_netlist` | nets + ambiguities → route | Computes `risk = Σ impact` over unresolved ambiguities, not counting missing values (ADR-0016) |
| `hitl_confirm` | ambiguities → `confirmations` | `interrupt()` with ≤ 3 highest-impact questions plus optional value fields (ADR-0016); resume applies the answers, then re-runs `netlist` |
| `parse_claims` | claims_raw → `claims` | Regex grammar plus an LLM fallback with a strict schema |
| `simulate` | nets + components → `sim` | ngspice batch → MNA fallback |
| `checks` | nets + components + sim → `violations` | Runs the catalogue in `config/checks.yaml` |
| `compare_claims` | claims + sim → more `violations` (source="claim") | Tolerance per quantity |
| `verbalize` | violations → `messages` | Constrained LLM + `validate()`; template fallback |
| `finalize` | → `status="complete"`, persist, emit `analysis_complete` | |
| `abstain` | → `status="abstained"` with reason and regions | |

## 4. Edges and routing
```
START → ingest → quality_gate
quality_gate --ok--> detect
quality_gate --fail--> END (status=needs_retake)
detect --n_components<2--> abstain
detect --else--> polarity → wires → netlist → validate_netlist
validate_netlist --risk==0--> parse_claims
validate_netlist --0<risk≤HITL_MAX and confirm_rounds<1--> hitl_confirm → netlist
validate_netlist --risk>HITL_MAX or confirm_rounds≥1 and risk>RESIDUAL_MAX--> abstain
parse_claims → simulate → checks → compare_claims → verbalize → finalize → END
abstain → END
```
`HITL_MAX`, `RESIDUAL_MAX` and per-ambiguity `impact` weights live in `config/thresholds.yaml`. **Tune them on the dev split only.**

### Impact scoring (how much an ambiguity matters)
- Polarity of an LED/diode/source → `impact = 1.0` (it flips the verdict).
- A junction vs crossover between two *different* candidate nets → `0.8`; within the same net → `0.0` (drop it).
- A dangling wire touching nothing → `0.3` (it could be an intentional open circuit).
- An unreadable value when no numeric check depends on it → `0.0`; otherwise `0.5`.

## 5. Human-in-the-loop (interrupt) implementation
```python
from langgraph.types import interrupt, Command

def hitl_confirm(state: AnalysisState) -> dict:
    top = sorted([a for a in state.ambiguities if a.id not in state.confirmations],
                 key=lambda a: -a.impact)[:3]
    answers = interrupt({"type": "confirmation_required",
                         "questions": [a.model_dump() for a in top]})
    return {"confirmations": {**state.confirmations, **answers},
            "events": [{"node": "hitl_confirm", "answered": list(answers)}]}
```
The API resumes with `graph.invoke(Command(resume=answers), config={"configurable": {"thread_id": sid}})`. The answers become **ground truth for this submission** and are logged. They are also free labelled data for improving the detector later (with consent).

## 6. tutor_graph
```
START → load_result → choose_target_violation → hint_policy → generate_hint
      → validate_hint → END (wait for student)
student_reply → classify_reply → {correct_explanation | partial | wrong | asks_for_answer | redraw_uploaded}
  correct_explanation → mark_resolved → next violation or summary
  partial / wrong     → escalate hint level (L1→L4) → generate_hint
  asks_for_answer     → if level<3: explain why we hint; else reveal (L4)
  redraw_uploaded     → run analysis_graph on new submission → diff violations → feedback
loop guard: max 6 tutor turns per violation, then reveal + summary
```
Hint levels and their content rules are in [07-llm-layer-and-tutoring.md](07-llm-layer-and-tutoring.md).

## 7. Checkpointing and persistence
- Dev: `SqliteSaver` (`langgraph-checkpoint-sqlite`). Prod: `PostgresSaver` (`langgraph-checkpoint-postgres`).
- Large artifacts (images, masks, SPICE decks) are **stored by URI**, never inline in state, so checkpoints stay small.
- `versions` records the detector weights hash, prompt versions, `checks.yaml` hash and simulator engine version, for reproducibility.

## 8. Streaming to UI
Each node appends to `events`. The SSE endpoint uses `graph.astream(..., stream_mode="updates")` and forwards a compact payload per node:
- `detect`: boxes plus classes (for the overlay animation)
- `netlist`: nets (for the clean schematic)
- `simulate`: node voltages
- `checks`: violations (red pulses)
- `verbalize`: messages
