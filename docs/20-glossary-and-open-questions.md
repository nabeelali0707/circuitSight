# 20 — Glossary, Open Questions, Day-1 Checklist

## Glossary
| Term | Meaning |
|---|---|
| **Netlist** | The list of components and which nodes (nets) each terminal connects to. It's the circuit's graph |
| **Net / node** | A set of terminals that are electrically the same point |
| **Junction vs crossover** | Two wires that connect (usually drawn with a dot) vs two wires that merely cross |
| **MNA** | Modified Nodal Analysis, the standard linear-algebra method for solving circuit voltages and currents |
| **ngspice** | An open-source SPICE circuit simulator; run here in batch mode |
| **Counterfactual simulation** | Re-simulating with one edit (e.g. a flipped diode) to produce evidence ("if flipped, X mA would flow") |
| **Truth contract** | The rule that the LLM may only verbalize violations the deterministic checker produced, enforced by `validate()` |
| **HITL** | Human-in-the-loop: the graph pauses and asks the student to resolve a perception ambiguity |
| **Abstention** | Declining to give a verdict when uncertainty is too high |
| **Selective prediction / risk–coverage** | Evaluating accuracy only on the answered cases, as a function of how many are answered |
| **BKT** | Bayesian Knowledge Tracing, a per-skill probability of mastery updated after each attempt |
| **BEA rubric** | Tutor-quality dimensions from the BEA 2025 shared task: mistake identification, location, guidance, actionability |
| **CGHD** | The Circuit Graph Hand-Drawn dataset of hand-drawn circuit images with boxes (Thoma et al.) |
| **Preregistration** | Hypotheses, metrics and thresholds written and frozen before looking at test results |
| **MCP** | Model Context Protocol, the standard way to expose tools and resources to LLM agents |

## Open questions (decide by the noted day)
| # | Question | Default if undecided | Decide by |
|---|---|---|---|
| Q1 | Which VLM for crop votes: Gemini Flash-class or Claude Haiku-class? | Run both on 50 dev crops; pick by accuracy/cost | Day 16 |
| Q2 | Keep `battery` and `dc_source` as separate classes? | Merge for detection; distinguish by the VLM crop if needed | Day 2 |
| Q3 | Is the Sketch2Feedback benchmark obtainable and matchable? | Drop the head-to-head | Day 1 |
| Q4 | Plain paper only, or support ruled/grid paper in v1? | Support ruled; grid only via suppression if time allows | Day 3 |
| Q5 | LED colour → forward voltage (red vs blue/white differ)? | One "generic LED" model; the student can pick a colour in the UI later | Day 12 |
| Q6 | How does the student identify "Vout" for claims? | Tap a node on the clean schematic to label it | Day 19 |
| Q7 | Pilot partner: academy or university juniors? | Whichever confirms first; book both | Day 10 |
| Q8 | Ultralytics licence for commercial use? | FYP fine; revisit before the first paid pilot | Before pilot billing |

## Day-1 verification checklist
These come from the research report or are assumptions. Verify each one and tick it in `docs/devlog.md`:
- [ ] Open arXiv:2602.18520 (Sketch2Feedback). Confirm the circuit micro-F1 numbers (0.329 vs 0.038), the 0.925 hallucination rate and its attribution, the statement on polarity/missing components, the benchmark sizes, and whether the benchmark data is released (where, and under what licence).
- [ ] Open arXiv:2512.10159. Confirm the polarity/current-direction failure-mode statements.
- [ ] Open arXiv:2602.00095 (EDU-CIRCUIT-HW). Confirm the 37.62%–85.43% recognition-error range.
- [ ] Open arXiv:2603.00925 and arXiv:2507.10579. Confirm the claims you cite.
- [ ] Download CGHD from Zenodo (record 14042961). Confirm the version, image count, class list (exact names for resistor, LED, diode, battery, junction, crossover, text, gnd), annotation format (any rotation or drafter metadata?), and licence.
- [ ] Ultralytics: confirm YOLO26 model names and availability, CPU training support, ONNX export, and the licence terms.
- [ ] Confirm ngspice installs on your OS and `ngspice -b` runs a sample deck.
- [ ] Confirm the current model IDs and prices for the VLM/LLM providers you have keys for.
- [ ] Confirm the MCP Python SDK import path and transport options in the current release.
- [ ] Literature search (Google Scholar + arXiv, 30 minutes): "hand-drawn circuit netlist simulation feedback". Confirm the novelty claim in [02 §5](02-research-foundation.md), or adjust it.
- [ ] Ask your supervisor about the ethics approval process and timeline.
