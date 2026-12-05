# 12 — 30-Day Solo Roadmap

**Rules:**
- Each day ends with a commit, plus a one-line entry in `docs/devlog.md`.
- **Gates** (G1–G4) are hard decisions. If a gate fails, take the fallback and don't push through.
- Leave the **last 3 days free of new features.**

## Week 1 — Perception foundations + dataset (Days 1–7)
| Day | Deliverable |
|---|---|
| 1 | Repo scaffold ([13](13-repo-setup-and-conventions.md)); run the Day-1 verification checklist ([20](20-glossary-and-open-questions.md)); download CGHD; list the real class names; write `training/class_map.yaml` |
| 2 | Convert CGHD → YOLO format with the reduced class set; split by drafter if possible; start CPU training **overnight**; time epoch 1 |
| 3 | `preprocess.py` (page warp, illumination, Sauvola) + quality gate + golden tests on 5 of your own photos |
| 4 | Write 30 base netlists + the variant generator (`eval/datasets/generate_variants.py`); print drawing sheets for the drawers |
| 5 | **Drawing session** with 5–8 classmates (consent forms signed); photograph everything; organize `eval/datasets/d_cs/` |
| 6 | Evaluate the detector on D-DET; export ONNX; write `detect.py` with calibration; **B0 baseline harness** working on 10 sketches |
| 7 | **Gate G1** (see below) → decide the detector path. Write `polarity.py` geometry vote. Devlog: the week's numbers |

**G1 — Detector gate (Day 7):** mAP@0.5 on the v1 classes (excluding `other`) ≥ **0.60** and LED/diode recall ≥ 0.75.
- Pass → YOLO26n path.
- Fail → hybrid path (YOLO proposals + VLM crop classification; [05 §2.3](05-perception-pipeline.md)). Continue training in the background with fixes (higher imgsz, more epochs).

## Week 2 — Netlist, simulation, checks, graph (Days 8–14)
| Day | Deliverable |
|---|---|
| 8 | `wires.py`: masking, skeleton, spur pruning, segment graph |
| 9 | Gap bridging + junction/crossover logic + terminal attachment; golden tests |
| 10 | `netlist.py` (union-find, ground, naming, validation) + `networkx` isomorphism scorer; netlist exact-match on dev |
| 11 | `sim/spice.py` (deck writer, ngspice CLI, parser) + `mna.py` fallback + property tests |
| 12 | Check catalogue C01–C07 + K01–K03 + counterfactual C04; golden decks |
| 13 | LangGraph `analysis_graph` end to end (no verbalizer yet: template messages); SQLite checkpointer; CLI `python -m app.run image.jpg` |
| 14 | **Gate G2** + the first dev-split benchmark: S vs B0 |

**G2 — Netlist gate (Day 14):** netlist exact-match ≥ **50%** on the dev split of clean (good-light) sketches.
- Pass → continue.
- Fail → **constrain the input**: a "draw on the CircuitSight sheet" mode (dotted grid + guidance like "draw dots at junctions, leave gaps at crossings"). Keep the full freehand evaluation as a reported result. This is a legitimate product decision; document it in an ADR.

## Week 3 — Product + LLM layer + MCP (Days 15–21)
| Day | Deliverable |
|---|---|
| 15 | FastAPI routes + SSE + artifact storage; human-in-the-loop interrupt/resume via the API |
| 16 | Polarity VLM votes (A + mirrored B) + value and switch crop reads; ambiguity impact scoring |
| 17 | Verbalizer + `validate()` + template fallback; tests for every validator rule |
| 18 | Frontend: capture + analysis screen with the animated overlay + clean schematic |
| 19 | Frontend: confirmation sheet, feedback cards with evidence, what-if sliders (`/counterfactual`) |
| 20 | `tutor_graph` + hint policy + redraw diff; `mastery/bkt.py`; `mastery-log-mcp` + `circuit-sim-mcp`; Claude Desktop demo config |
| 21 | **Gate G3**: end-to-end on a phone over the internet; deploy the API (CPU container) + frontend (Vercel); LangSmith tracing verified |

**G3 — Product gate (Day 21):** a real phone photo → result in ≤ the latency budget, with no manual steps. Fail → cut live in-browser boxes, the teacher dashboard and the Sheets export (in that order).

## Week 4 — Evaluation, pilot, write-up (Days 22–30)
| Day | Deliverable |
|---|---|
| 22 | Tune thresholds on **dev only**; finalize and **freeze** `eval/preregistration.md` (commit hash) |
| 23 | Run the full test-split evaluation: all systems + ablations; generate `eval/reports/eval-v1.md` |
| 24 | Pilot session 1 with 10–20 students (academy or juniors): usability survey (SUS), consented sketch collection (D-PILOT) |
| 25 | Teacher dashboard (minimal) + teacher interview; label D-PILOT; tutor-quality rating (H5) with a second rater |
| 26 | **Gate G4**: freeze features. Fix pilot-blocking bugs only |
| 27 | Record the demo video (30 s + 3 min, [18](18-demo-script.md)); landing page with a waitlist |
| 28 | Thesis chapters: Method, Results, Discussion ([19](19-fyp-thesis-outline.md)) |
| 29 | Thesis: Intro, Related Work, Limitations; README polish; reproducibility instructions |
| 30 | Buffer. Rehearse the defence; send the pilot-proposal emails ([17](17-startup-and-gtm.md)) |

## Scope-cut order (when behind schedule)
1. In-browser live boxes
2. Sheets/Classroom export
3. Teacher dashboard (keep the CSV export through MCP)
4. B2 classical-CV baseline
5. C08/C10/C11 checks
6. Tutor redraw diff (keep the single-pass hints)

**Never cut:** B0 baseline, the planted-error test set, the verbalizer validator, abstention/human-in-the-loop, the preregistration freeze.

## Weekly review template (`docs/devlog.md`)
```
## Week N review
- Shipped:
- Metrics (dev): det mAP, netlist EM, S vs B0 F1, halluc rate, p50 latency, $/sketch
- Gate decision:
- Biggest risk next week:
- Scope cut (if any):
```
