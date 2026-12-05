# 19 — FYP Thesis Outline

**Working title:** *CircuitSight: Simulation-Grounded, Uncertainty-Aware Feedback on Hand-Drawn Circuit Diagrams Without GPU Training*

| Ch. | Title | Contents | Source docs | Target pages |
|---|---|---|---|---|
| 1 | Introduction | The problem (feedback on student circuit drawings); why general VLMs fail; contributions (4 bullets from [02 §5](02-research-foundation.md)); thesis structure | 01, 02 | 4–5 |
| 2 | Background & Related Work | 2.1 Hand-drawn diagram recognition (CGHD, detection); 2.2 VLMs on student work (FERMAT family, DrawEduMath aftermath, EDU-CIRCUIT-HW); 2.3 Neuro-symbolic / grammar-in-the-loop feedback (Sketch2Feedback); 2.4 LLM circuit reasoning failures; 2.5 Intelligent tutoring and BKT; BEA tutoring rubric; 2.6 Selective prediction / abstention | 02 | 8–10 |
| 3 | System Design | Architecture; LangGraph state machine; the truth contract; MCP interfaces; zero-GPU deployment profile | 03, 04, 07, 08 | 8–10 |
| 4 | Perception | Preprocessing; detector training on CPU; polarity voting; wire tracing (junction/crossover); netlist construction; confidence and ambiguity scoring | 05 | 8–10 |
| 5 | Verification & Feedback | SPICE/MNA; check catalogue; counterfactual evidence; claim comparison; constrained verbalizer + validator; hint policy; mastery | 06, 07 | 6–8 |
| 6 | Evaluation Methodology | RQs; datasets (D-DET, D-CS recipe, D-PILOT); baselines and ablations; metrics; preregistration; statistics | 11 | 5–6 |
| 7 | Results | Detector results; end-to-end H1–H4 tables with CIs; ablations; risk–coverage; error analysis by stage; cost/latency; H5 exploratory; pilot usability (SUS) | eval reports | 8–10 |
| 8 | Discussion | What worked and why; where perception limits the pipeline; comparison with the findings of papers K/L; implications for EdTech; threats to validity | 11 §7, 16 | 4–5 |
| 9 | Product & Commercialization | ICP, pilot learnings, pricing hypotheses, moat (keep it short; many committees value this) | 17 | 2–3 |
| 10 | Conclusion & Future Work | Summary; FBDs, AC, breadboards, Urdu; fitted BKT parameters with more data | — | 2 |
| A | Appendices | Prompts (versioned); the check catalogue; consent forms; preregistration (frozen); more failure cases; reproduction guide | prompts/, 06, 16 | — |

## Figures to produce
1. Architecture diagram (from [03](03-system-architecture.md)).
2. The LangGraph state machine (export with `graph.get_graph().draw_mermaid_png()`).
3. The perception stages on one sketch: original → warped → ink mask → skeleton → nets coloured → clean schematic.
4. The polarity voting illustration (crop, mirrored crop, geometry density profile).
5. Results bar charts with CI error bars (S vs B0/B1/B2).
6. The risk–coverage curve (S-abstain).
7. A confusion matrix by error type.
8. A failure-case gallery (6–10 examples with what went wrong at which stage).

## Reproducibility statement (template)
"All code is at tag `eval-v1` (commit `<hash>`). Detector weights SHA-256 `<hash>`. Prompts: verbalizer v`<n>`, polarity v`<n>`. Check catalogue hash `<hash>`. LLM models `<ids>`, queried between `<dates>`, temperature 0. The test split manifest is at `eval/splits/test.sha256`. The preregistration was frozen at commit `<hash>` before any test-set evaluation."
