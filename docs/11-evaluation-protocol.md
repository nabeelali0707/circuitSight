# 11 — Evaluation Protocol (FYP core)

> Copy sections 3–6 into `eval/preregistration.md` and **freeze it** (commit hash + date) before the first test-set run. After freezing, only the dev split may be used for tuning. `CLAUDE.md` rule 5 enforces this.

## 1. Research questions
- **RQ1:** Does grounding feedback in a recovered netlist + simulation detect student circuit errors more accurately than a single-call VLM?
- **RQ2:** Does it reduce hallucinated feedback (claimed errors that aren't there)?
- **RQ3:** Can uncertainty-aware perception with human-in-the-loop confirmation and abstention raise accuracy on the cases it answers, and at what coverage cost?
- **RQ4 (exploratory):** Is constrained feedback pedagogically better (BEA rubric) than unconstrained VLM feedback?

## 2. Datasets
| ID | Source | Size (target) | Ground truth | Used for |
|---|---|---|---|---|
| D-DET | CGHD subset, v1 classes, held-out split | ~15% of the selected CGHD images | Bounding boxes (dataset) | Detector mAP, per-class AP |
| D-CS | **Self-collected CircuitSight set** | 150 sketches: ~40 correct + ~110 with planted errors | Hand-made `netlist.json` + `errors.json` per sketch | End-to-end (main results) |
| D-S2F | Sketch2Feedback Circuit-10 (if available) | As released | As released | Head-to-head with paper K (only if the protocol can be matched) |
| D-PILOT | Real student sketches from the pilot (consented) | 30–60 | Labelled after the fact by you + a teacher | External validity (descriptive) |

### 2.1 Building D-CS in 2 days (the planted-error recipe)
1. Write **30 base circuits** as netlists (voltage divider, LED + resistor, two LEDs in parallel, series lamps, battery + switch + lamp, mixed series-parallel...).
2. For each, derive variants by planting exactly one error type: reversed LED/diode (C04), missing current-limiting resistor (C05), shorted source (C03), open circuit / break (C06), bypassed component (C07), opposing batteries (C08), reversed polarized capacitor (C10), and wrong claim (K01–K03, attach a wrong claim to an otherwise correct circuit).
3. Recruit **5–8 drawers** (consenting classmates). Each draws assigned variants by hand on paper with their own style. Photograph each under two conditions: good light, and indoor/phone shadow.
4. Labels come **from the generator netlist** (exact), not from looking at the photo. Verify each drawing matches its intended netlist with a 10-second human check; discard mismatches.
5. **Split:** 30% dev / 70% test, **stratified by error type and grouped by drawer** (no drawer appears in both). Write the test file list hashes to `eval/splits/test.sha256`.

Error-type balance target (test split): at least 10 instances per error type. If time is short, cut C08/C10 first.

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

> **Implementation note (v1 harness):**
> - `eval/datasets/generate.py` builds D-CS: 21 base circuits × planted errors = 119 variants in `eval/datasets/dcs/<variant>/` (`netlist.json`, `errors.json`, `claims.json`, `meta.json`), plus `ASSIGNMENTS.md` for drawers. Gold = checker output on the generator netlist, restricted to the scored types, with the planted pair asserted present. True consequences stay in the gold set (e.g. two equal opposing cells give C08 + C06). C08 and C10 have only 2 and 1 base(s) so far: add bases before the test run if they are kept.
> - Photos go in the variant folder as `photo_<drawer>_<good|shadow>.jpg` (pseudonymous drawer codes; git-ignored). `eval/splits/make_split.py` writes `dev.txt`, `test.txt` and `test.sha256` (grouped by drawer, stratified) and refuses to overwrite an existing `test.sha256`.
> - `eval/run.py` systems: `oracle-netlist` (perception upper bound), `full` (S with oracle HITL: each question gets the option whose netlist has the smallest graph edit distance to the ground truth), `nohitl` (first option), `abstain` (any question → abstain), `b0` (single VLM via the `frontier` LLM tier). Netlist systems are aligned to gold IDs by optimal graph edit path (`eval/align.py`); B0 by the written label, else by a kind that is unique in the gold. `--split test` is refused until `eval/preregistration.md` says `**Status:** FROZEN`.
> - `eval/score.py` implements §4 (micro/type F1, hallucination rates, per-type recall, verdict accuracy, coverage, risk–coverage, paired bootstrap, exact McNemar, Holm).
> - B1 (`--system b1`, `prompts/baseline_netlist_vlm.md`): the VLM transcribes a netlist (fixed terminal order per kind), `b1_netlist` builds it, and our simulation and checks run on it. An invalid transcription counts as no output (lower coverage).
> - Ablations (`--ablation a|b|c|e`, `eval/ablations.py`) are patches that exist only while the eval runs, so production code has no eval flags. Ablation d is measured on raw LLM bundles, not with the runner. Reports are named `<split>-<system>+abl-<x>-<stamp>`.
> - Not built yet: B2, the risk–coverage plot.

## 7. Threats to validity (put these in the thesis)
- **Planted errors ≠ natural errors.** D-PILOT gives a small external check.
- **Drawers are university students, not the target school students.** Their handwriting style may differ.
- **The oracle HITL overstates real-student accuracy.** Report S-noHITL and S-abstain too.
- **Baseline prompt sensitivity:** use 2 prompt variants for B0 and report the best (a conservative comparison).
- **Builder as rater (H5):** blind the raters and include a second rater.
- **Model drift:** API models change. Record model IDs and dates.

> **Interim real-photo dev set (B5a, 2026-12-10):** until D-CS photos exist, `eval/datasets/dev/` holds draft reference netlists for 40 CGHD photos (tier `dev` and tier `tracer`), see `docs/research/b5-dev-set.md`. It is not D-CS and not a test set.
