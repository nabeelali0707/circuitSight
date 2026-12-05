# 03 — System Architecture

## 1. Architectural principles
1. **Separation of perception, verification and language.** Each layer has typed inputs and outputs and can be evaluated alone (this is what makes ablations possible).
2. **Deterministic core.** Netlist construction, simulation and checks are pure functions of their inputs. LLMs sit only at the edges: reading small crops, and phrasing.
3. **Uncertainty is data.** Every perception output carries a confidence. Low confidence becomes a graph branch (ask or abstain), not a hidden default.
4. **Zero GPU.** Local inference uses ONNX Runtime on CPU. Larger vision reasoning goes to VLM APIs on *small crops*, not whole images, to bound cost and hallucination.
5. **Everything traced.** Every node is a LangSmith run, and every artifact (mask, netlist, SPICE deck) is stored per submission for replay.

## 2. Component diagram
```
┌──────────────────────────── apps/web (Next.js) ────────────────────────────┐
│ Capture ─ Result Overlay ─ Clean Schematic ─ Tutor Chat ─ Sliders ─ Teacher │
│   │ (optional onnxruntime-web live boxes)            ▲ SSE progress events  │
└───┼──────────────────────────────────────────────────┼─────────────────────┘
    │ HTTPS (multipart image + claims JSON)            │
┌───▼──────────────────────── apps/api (FastAPI) ──────┴─────────────────────┐
│  routes_sessions / routes_submissions / routes_confirm / routes_mastery     │
│                │                                                            │
│        ┌───────▼──────── LangGraph "analysis graph" ──────────────────┐    │
│        │ ingest → quality_gate → detect → polarity → wires → netlist  │    │
│        │   → validate_netlist ─(low conf)→ HITL interrupt ─┐          │    │
│        │   → simulate → checks → claims → verbalize → tutor ◄┘         │    │
│        │   → await_redraw (loop) → update_mastery                     │    │
│        └──────┬───────────┬───────────────┬───────────────┬──────────┘    │
│               │           │               │               │                │
│     perception/      sim/ (ngspice,   llm/ (client,   MCP clients ─────────┼──► circuit-sim-mcp
│     (ONNX, OpenCV)   MNA, checks)     verbalizer)                          │──► mastery-log-mcp
│                                                                             │──► (optional) Sheets/Classroom MCP
│  Checkpointer (SQLite/Postgres) ◄── LangGraph state persistence             │
│  Artifact store (local disk / S3-compatible / Supabase Storage)             │
│  DB (SQLAlchemy): sessions, submissions, components, nets, violations, ...  │
└─────────────────────────────────────────────────────────────────────────────┘
          │ traces                                   │ eval runs
          ▼                                          ▼
      LangSmith                               eval/ runners + reports
```

## 3. Request lifecycle (happy path)
1. **Create a session.** `POST /v1/sessions` with a pseudonymous `student_id` and an optional `assignment_id`.
2. **Submit.** `POST /v1/sessions/{id}/submissions` with the image plus `claims[]`. The API strips EXIF, stores the image, creates the submission row, and starts a graph run on a thread whose `thread_id` is the `submission_id`.
3. **Stream.** The client subscribes to `GET /v1/submissions/{sid}/events` (SSE) and receives one event per node: `node_started`, `node_finished` with a small payload (boxes, netlist preview, violations).
4. **Human-in-the-loop, if triggered.** The graph interrupts and emits a `confirmation_required` event with questions (e.g. "Is this a junction?", "Which way does this LED point?"). The client answers via `POST /v1/submissions/{sid}/confirmations`, which resumes the graph.
5. **Result.** The final event, `analysis_complete`, carries the full `AnalysisResult` ([09-data-model-and-api.md](09-data-model-and-api.md)).
6. **Tutoring.** Student replies go to `POST /v1/submissions/{sid}/tutor` and continue the same thread. A redraw creates a new submission linked by `parent_submission_id`, and the graph re-verifies.
7. **Mastery.** On the final verdict, `update_mastery` calls `mastery-log-mcp.record_attempt`.

## 4. Modules and responsibilities
| Module | Responsibility | Deterministic? | Spec |
|---|---|---|---|
| `perception.preprocess` | Page detection, perspective warp, illumination normalization, binarization, grid suppression | Yes | [05](05-perception-pipeline.md) |
| `perception.detect` | YOLO26n ONNX inference, NMS, class mapping, confidence calibration | Yes (fixed weights) | [05](05-perception-pipeline.md) |
| `perception.polarity` | Orientation and polarity per polar component (geometry + VLM crop votes) | Partly (VLM) | [05](05-perception-pipeline.md) |
| `perception.wires` | Masking, skeletonization, gap bridging, junction/crossover resolution, terminal attachment | Yes | [05](05-perception-pipeline.md) |
| `perception.netlist` | Union-find nodes, ground selection, value parsing, netlist validation | Yes | [05](05-perception-pipeline.md) |
| `sim.spice` / `sim.mna` | DC operating point | Yes | [06](06-simulation-and-checks.md) |
| `sim.checks` | Constraint catalogue → `Violation[]` | Yes | [06](06-simulation-and-checks.md) |
| `sim.claims` | Parse and compare student claims with simulation | Yes | [06](06-simulation-and-checks.md) |
| `llm.verbalizer` | Violations → student-facing messages, plus a validator | LLM + deterministic gate | [07](07-llm-layer-and-tutoring.md) |
| `llm.tutor` | Socratic hint policy, hint levels | LLM + policy state machine | [07](07-llm-layer-and-tutoring.md) |
| `mastery.bkt` | Per-skill Bayesian Knowledge Tracing | Yes | [07](07-llm-layer-and-tutoring.md) |
| `mcp/*` | Expose sim and mastery as MCP tools | Yes | [08](08-mcp-servers.md) |

## 5. Why LangGraph (and not a plain function chain)
- **Cycles:** the tutor ↔ redraw ↔ re-verify loop is a real cycle with state carried across turns.
- **Interrupts:** human-in-the-loop confirmation needs a pause-and-resume step that survives server restarts. LangGraph checkpointers provide this.
- **Per-node tracing and replay:** you can re-run a submission from the `simulate` node after fixing a check, without paying for perception again.
- **Conditional routing:** quality gate, abstain, no-violation and loop-limit branches.

## 6. Why MCP (and not just internal function calls)
- The **simulator and checks become a reusable tool**. Claude Desktop, a teacher's own agent, or a future LMS plugin can call `simulate_netlist` / `check_circuit` directly. This is a product surface (an "API for circuit truth"), not just plumbing.
- The **mastery log** is the integration point for schools. Swapping SQLite for Google Sheets or Classroom only changes one MCP server.
- In-process, the graph still calls the same Python functions directly, which avoids MCP overhead on the hot path. MCP is the external interface. See [ADR-0005](adr/0005-mcp-as-external-interface.md).

## 7. Deployment (zero-GPU)
| Piece | Dev | Demo / pilot |
|---|---|---|
| API + graph | `uvicorn` locally | One container (2 vCPU / 4 GB is a starting estimate; measure) on any CPU host, e.g. Fly.io, Railway, Render or a VPS |
| ngspice | System package in the container (`apt-get install ngspice`) | Same |
| Detector | ONNX file baked into the image (nano model; small) | Same |
| DB / checkpointer | SQLite | Postgres (Supabase) |
| Artifacts | Local `./data/` | S3-compatible bucket / Supabase Storage, with 30-day lifecycle deletion |
| Frontend | `pnpm dev` | Vercel |
| MCP servers | stdio, launched by the client | Also exposed over streamable HTTP for remote clients (optional) |
| Tracing | LangSmith (free/dev tier) | Same, with PII scrubbing on |

## 8. Failure handling
| Failure | Behaviour |
|---|---|
| Image blurry, too dark, or page not found | `quality_gate` → `needs_retake` with a specific tip ("move closer", "avoid shadow") |
| Detector finds < 2 components | Abstain: "I couldn't find a circuit here" |
| Ambiguous junctions or polarity above the HITL budget | Interrupt with at most 3 questions; if more remain → abstain with highlighted regions |
| Netlist invalid (dangling terminals that aren't open-circuit candidates) | Shown as a perception warning, **not** a student error, unless confirmed by HITL |
| ngspice fails or doesn't converge | Fall back to MNA (linear only); if that fails too → report "simulation unavailable", structural checks still run |
| VLM/LLM API error | Retry with backoff (2 tries). Polarity falls back to geometry-only with lower confidence, which pushes it toward HITL. The verbalizer falls back to template messages per check ID (always available) |
| Verbalizer output fails validation | One regeneration; then template messages |

## 9. Security
- Server-side size and type limits on uploads (JPEG/PNG/HEIC, ≤ 10 MB); images are re-encoded.
- Rate limiting per session or IP.
- MCP servers expose read-only or append-only tools. No shell or file access tools.
- Prompt-injection surface: text written on the sketch is treated as data. Crop prompts tell the VLM to ignore instructions inside images, and outputs are schema-validated, so free text never drives control flow.
