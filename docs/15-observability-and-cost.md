# 15 — Observability, Latency and Cost

## 1. Tracing (LangSmith)
- One trace per graph run (`run_name = "analysis:{submission_id}"`); child runs per node and per LLM call.
- Metadata on every trace: `student_level`, `versions` (detector hash, prompt versions, checks hash), `split` (for eval runs), `engine`.
- Tag eval runs per system (`B0-gemini`, `S-full`, ...) and use LangSmith experiments to compare.
- **PII:** images and claims can contain names written on paper. In prod, set input/output hiding for image payloads and log only URIs. Never send student names; IDs only.
- Braintrust is an optional alternative. Choose one and don't run both.

## 2. Metrics to emit (structlog → any log backend)
- `node_latency_ms{node}`, `graph_latency_ms`, `llm_calls{node,model}`, `llm_tokens{in,out}`, `cost_usd`
- `hitl_rate`, `abstain_rate`, `needs_retake_rate`, `validator_fail_rate`, `template_fallback_rate`
- `violations_by_check`, `ngspice_fail_rate`

## 3. Budgets (design targets for v1; replace with measured values in Week 3)
| Stage | Target p50 | Notes |
|---|---|---|
| Upload + preprocess | ≤ 1.0 s | Server-side resize |
| Detection (ONNX CPU) | ≤ 0.5 s | Nano model, 640 px |
| Polarity votes | ≤ 2.5 s | Parallel crop calls (asyncio.gather) |
| Wires + netlist | ≤ 0.7 s | |
| Simulation + checks (incl. counterfactuals) | ≤ 0.5 s | ngspice per run is usually fast for tiny circuits; measure |
| Verbalizer | ≤ 2.5 s | Stream to the UI |
| **Total** | **≤ 8 s p50, ≤ 15 s p95** | Excluding human-in-the-loop wait |

**Cost target:** ≤ US$0.02 per sketch at list API prices, a design target. Levers:
- crops, not full images, for VLM calls
- skip the VLM vote when the geometry confidence is very high *and* the dev data shows geometry is reliable for that class
- cache by image hash
- use a fast model for crops, and the strong model only for the verbalizer and tutor

Compute the actual per-sketch cost from logged tokens × current prices and report it in the thesis.

## 4. Dashboards (minimal)
A single page in the teacher/admin UI (or LangSmith dashboards) showing the last 7 days: submissions, p50/p95 latency, cost, abstain/human-in-the-loop rates, top checks fired, and validator failures.
