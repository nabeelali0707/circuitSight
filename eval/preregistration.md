# CircuitSight — Pre-registration (D-CS evaluation)

**Status:** DRAFT — not frozen. Edit freely until the freeze.

To freeze (once, right before the first test-split run): fill in the table below, change the
status line to `**Status:** FROZEN`, commit, and tag the commit `eval-v1`. After that this file
and `eval/splits/test.sha256` must not change (CLAUDE.md rule 5). `eval/run.py` refuses the
test split until the status line reads FROZEN.

| Frozen item | Value |
|---|---|
| Freeze date | _(fill at freeze)_ |
| Code commit / tag | _(fill at freeze)_ `eval-v1` |
| `config/checks.yaml` hash | _(from a dev report's `versions`)_ |
| `config/thresholds.yaml` hash | _(from a dev report's `versions`)_ |
| Prompt versions | _(from a dev report's `versions`)_ |
| Detector weights hash | _(from a dev report's `versions`)_ |
| Test split | `eval/splits/test.sha256` (n = _) |
| Scored error types | C03, C04, C05, C06, C07, C08, C10, K01, K02, K03 (C01, C02, C09 are not scored) |
| Gold labels | checker output on the generator netlist, restricted to the scored types; the planted pair is asserted present (`eval/datasets/generate.py`) |

The sections below are copied from docs/11 §3–6.

## 3. Systems compared
| ID | System | Description |
|---|---|---|
| B0 | **Single VLM** | One call: photo + claims → JSON list of errors (`prompts/baseline_single_vlm.md`). Run on 2 frontier VLMs (e.g. one Gemini-class, one Claude-class) |
| B1 | **VLM → netlist → checks** | The VLM transcribes the netlist from the photo (JSON), then *our* checks and simulation run. This isolates "learned detector + tracing" vs "VLM perception" |
| B2 | **Classical-CV grammar** (optional) | Contour/Hough-based detection instead of YOLO, then our checks. Approximates the paper-K style perception |
| S | **CircuitSight full** | YOLO26n + polarity votes + wire tracing + sim checks + constrained verbalizer. Human-in-the-loop answered by an **oracle** from ground truth (simulating a truthful student) |
| S-noHITL | CircuitSight, no confirmation | Ambiguities resolved by the highest-confidence option |
| S-abstain | CircuitSight with abstention, no HITL | Abstains above the risk threshold |

Ablations of S: (a) no polarity voting (geometry only), (b) no mirrored VLM vote, (c) no counterfactual simulation (structural checks only), (d) no verbalizer validator, (e) no gap bridging.

## 4. Metrics
**Unit of analysis:** the sketch. A system output = the set of `(error_type, component)` pairs it reports.
- **Error detection micro-F1** over `(error_type, component)` pairs (primary).
  - **Component alignment:** baselines name components arbitrarily. Align predicted components to ground truth by **kind + the student's written label** (e.g. "R2", "LED"). Where alignment is ambiguous, back off to `(error_type, component_kind)`.
  - For fairness, **all systems** are also scored at the coarser level, sketch-level **error-type F1**. The coarser score is reported alongside the primary one.
- **Hallucination rate** = reported pairs not in ground truth ÷ all reported pairs (primary for RQ2). Also report the **any-hallucination rate** per sketch.
- **Per-error-type recall**, especially C04 (polarity), for H3.
- **Sketch-level verdict accuracy** ("has an error / is correct").
- **Selective prediction:** coverage (fraction not abstained), selective micro-F1, and a risk–coverage curve.
- **Perception diagnostics:** detection mAP@0.5 and @0.5:0.95 (D-DET); netlist exact-match rate and net-pair F1 (D-CS).
- **Operational:** p50/p95 latency, cost per sketch (USD), HITL questions per sketch.
- **Truth-contract violations** (ablation d): the fraction of raw LLM bundles failing `validate()`.

## 5. Pre-registered hypotheses and thresholds (proposed: finalize before the test run)
| H | Statement | Test | Success threshold |
|---|---|---|---|
| H1 | S micro-F1 > best B0 micro-F1 on the D-CS test split | Paired bootstrap (10,000 resamples over sketches), 95% CI of the difference | CI lower bound > 0 **and** point difference ≥ 0.15 |
| H2 | S hallucination rate < best B0 | Paired bootstrap on the difference | CI upper bound of (S − B0) < 0, **and** S ≤ 0.5 × B0 |
| H3 | S C04 recall > best B0 C04 recall | McNemar's test on paired per-instance detections | p < 0.05 (one-sided) |
| H4 | S-abstain selective micro-F1 > S-noHITL micro-F1 at coverage ≥ 0.70 | Bootstrap CI | CI lower bound > 0 at a threshold chosen on dev |
| H5 | Constrained hints > unconstrained on the BEA rubric mean | Wilcoxon signed-rank (exploratory) | Reported descriptively; p-value not used as a claim |

Multiple comparisons: H1–H3 are the confirmatory family; apply Holm–Bonferroni. Everything else is exploratory.

**What counts as a negative result (and is still a valid FYP):** if H1 fails, report where the pipeline loses (the perception diagnostics will show whether detection, tracing or polarity caused it). Paper K's failure analysis shows this kind of decomposition is itself a contribution.

## 6. Procedure
1. Freeze code at tag `eval-v1`, the prompts' versions, the `checks.yaml` hash, the detector weights hash and the thresholds.
2. Run B0 (both VLMs), B1, B2 (if built), S, S-noHITL, S-abstain and the ablations on the test split. LLM temperature 0; fix seeds; cache responses.
3. Score with `eval/score.py` (unit-tested on synthetic outputs).
4. Generate `eval/reports/eval-v1.md`: tables, CIs, risk–coverage plot, a confusion matrix by error type, and **10 qualitative failure cases** with images.
5. Log every run in the `eval_runs` table and LangSmith (an experiment per system).
