# 02 — Research Foundation

> Source: the research report produced earlier in this conversation. IDs and dates below are as reported there. **Re-open each paper on Day 1** and confirm the numbers you plan to cite (checklist in [20-glossary-and-open-questions.md](20-glossary-and-open-questions.md)). Several anchors are 2026 preprints; cite them as preprints.

## 1. The gap in one paragraph
VLMs are good at **solving** circuit problems and bad at **faithfully reading and judging a student's own diagram**. On student-style circuit diagrams, an end-to-end multimodal model scored near zero in the reported benchmark. A grammar-in-the-loop pipeline did better but still hallucinated errors, and its authors attributed that mainly to classical-CV detection false positives. Neither approach reliably detected **missing components** or **wrong polarity**. CircuitSight attacks exactly this gap. It replaces classical-CV detection with a learned CPU detector, adds a **simulation gate** (not just structural rules), and resolves polarity with a dedicated, voted check that can abstain.

## 2. Anchor papers

### K — Sketch2Feedback (primary anchor)
- **Title:** *Sketch2Feedback: A Grammar-in-the-Loop Framework for Rubric-Aligned Feedback on Student STEM Diagrams*
- **ID / date:** arXiv:2602.18520, 19 Feb 2026. https://arxiv.org/abs/2602.18520
- **Mechanism:** four stages: perception → symbolic graph → constraint check → constrained VLM. The VLM is constrained so it cannot fabricate errors that the checker did not detect.
- **Reported results we build on:**
  - On circuits, the grammar-in-the-loop pipeline beat an end-to-end LMM (micro-F1 **0.329 vs 0.038**).
  - On free-body diagrams the end-to-end model won (**0.471 vs 0.263**). This is why FBDs are out of v1 scope.
  - It reported a high circuit hallucination rate (**0.925**) and attributed it to classical-CV false positives. It named learned detectors as "the single highest-impact improvement".
  - Neither model detected missing components or wrong polarity.
  - Benchmarks are synthetic with a small number of test items (reported as about 40 per benchmark).
- **What we take:** the four-stage separation, and the constrained-verbalizer contract.
- **What we change:** a learned detector (YOLO26n, trained on CGHD); simulation-backed checks; voted polarity resolution; human-in-the-loop confirmation instead of silent guesses; a tutoring loop on top.

### L — LLM circuit-analysis failure modes
- **Title:** *Enhancing Large Language Models for End-to-End Circuit Analysis Problem Solving*
- **ID / date:** arXiv:2512.10159, 10 Dec 2025. https://arxiv.org/abs/2512.10159
- **Relevant finding:** benchmarking Gemini 2.5 Pro on undergraduate circuit-analysis problems revealed two dominant failure modes. The first is hallucinated circuit recognition, especially **source polarity**. The second is wrong reasoning, such as current-direction assumptions.
- **What we take:** polarity and current direction are the specific things to verify deterministically. They motivate our dedicated polarity stage and our netlist-plus-simulator verification.

### F — EDU-CIRCUIT-HW (supporting)
- **Title:** *EDU-CIRCUIT-HW: Evaluating Multimodal Large Language Models on Real-World University-Level STEM Student Handwritten Solutions*
- **ID / date:** arXiv:2602.00095 (v3 30 Apr 2026). https://arxiv.org/abs/2602.00095
- **Relevant finding:** across 1,334 authentic university circuit-analysis solutions, recognition errors appeared in **37.62%** (best model reported) to **85.43%** of solutions. These errors stay hidden by coarse grading but surface under point-level rubrics.
- **What we take:** evidence that "the model read it right" cannot be assumed. This justifies explicit perception-confidence routing.

### E — Aftermath of DrawEduMath (problem framing)
- **Title:** *The Aftermath of DrawEduMath: Vision Language Models Underperform with Struggling Students and Misdiagnose Errors*
- **ID / date:** arXiv:2603.00925, 1 Mar 2026. https://arxiv.org/abs/2603.00925
- **Relevant finding:** 11 VLMs underperform on work from students who need more help, and struggle most on questions about assessing student error.
- **What we take:** a general motivation. Diagnosis of student work is the hard part, not solving.

### M — BEA 2025 Shared Task (tutoring quality rubric)
- **Title:** *Findings of the BEA 2025 Shared Task on Pedagogical Ability Assessment of AI-powered Tutors*
- **ID / date:** arXiv:2507.10579, Jul 2025. https://arxiv.org/abs/2507.10579
- **Use:** its rubric dimensions (mistake identification, mistake location, guidance, actionability) score our tutor turns. See [07-llm-layer-and-tutoring.md](07-llm-layer-and-tutoring.md).

### N — MathTutorBench (supporting)
- **Title:** *MathTutorBench: A Benchmark for Measuring Open-ended Pedagogical Capabilities of LLM Tutors*
- **ID / date:** arXiv:2502.18940, Feb 2025 (EMNLP 2025).
- **Use:** the argument that subject expertise does not automatically translate into good teaching. It justifies an explicit hint policy instead of "just ask the LLM to help".

## 3. Datasets and tools
| Resource | Details (as reported) | Use in CircuitSight | Licence note |
|---|---|---|---|
| **CGHD** (hand-drawn circuit diagrams), Thoma et al., ICDAR 2021, arXiv:2107.10373 | Zenodo record (v14, Nov 2024): 3,173 images, 59 classes, 245,962 bounding boxes. https://zenodo.org/records/14042961 | Train and evaluate the YOLO26n detector on a reduced class set | CC BY 4.0. Verify on download |
| **Sketch2Feedback Circuit-10 benchmark** | Released with paper K (per report) | Head-to-head comparison with paper K | **Verify availability and licence on Day 1.** If it's unavailable, drop that comparison and rely on the self-collected set |
| **Self-collected CircuitSight set** | About 150 sketches drawn by you and consenting classmates, with planted errors | End-to-end evaluation with exact ground truth | Your own data; consent forms required |
| **Ultralytics YOLO26** | Released 14 Jan 2026; the nano model reported up to 43% faster CPU inference than YOLO11n | Detector backbone, exported to ONNX | AGPL-3.0 for Ultralytics code. Check licence implications for commercial use (see [ADR-0002](adr/0002-learned-detector-yolo26n.md)) |
| **ngspice** | Open-source SPICE simulator | Deterministic DC operating point | BSD-style; fine for commercial use. Verify |

## 4. Hypotheses (formal versions are in [11-evaluation-protocol.md](11-evaluation-protocol.md))
- **H1 (main):** on hand-drawn DC circuits, the CircuitSight pipeline (learned detector → netlist → simulation and constraint checks → constrained verbalizer) achieves **higher error-detection micro-F1** than a single-call frontier VLM given the same photo.
- **H2 (hallucination):** CircuitSight's **feedback hallucination rate** (reported errors not in ground truth ÷ reported errors) is **substantially lower** than the single-call VLM's.
- **H3 (polarity):** the voted polarity stage plus simulation detects **reversed-polarity errors** (LED, diode, source) at a higher recall than the end-to-end VLM. This targets the failure that paper K reported neither model handled.
- **H4 (selective accuracy):** with abstention enabled, accuracy on non-abstained sketches is higher than without abstention, at a coverage we report.
- **H5 (exploratory, tutoring):** constrained-verbalizer hints score higher on the BEA rubric dimensions than unconstrained VLM feedback, judged blind by two human raters.

## 5. Novelty statement (for the FYP committee)
1. The **first**, to our knowledge (verify with a literature search in Week 1), open pipeline that runs a **SPICE simulation on a netlist recovered from a student's hand-drawn sketch** to ground tutoring feedback. Paper K checks structural constraints; we add electrical behaviour (operating point, LED forward current, short-circuit current) and claim comparison.
2. **Uncertainty-aware perception with human-in-the-loop confirmation** as a first-class graph state, measured with selective-prediction metrics.
3. **A truth contract between checker and LLM**, enforced by a deterministic validator (violation IDs plus a numeric whitelist), with an ablation measuring its effect.
4. **A zero-GPU deployment profile**: a CPU-trained nano detector, ONNX inference, and API-only VLM calls for small crops.

## 6. What we must NOT claim
- That we "beat Sketch2Feedback" if we didn't run on its benchmark under its protocol.
- Any learning-gain effect from a 10–20 student pilot. Report it as usability and feasibility only.
- That polarity detection is "solved". Report recall with confidence intervals and failure examples.
