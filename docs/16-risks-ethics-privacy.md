# 16 — Risks, Ethics and Privacy

## 1. Risk register
| # | Risk | Likelihood | Impact | Mitigation | Owner trigger |
|---|---|---|---|---|---|
| R1 | **Wire topology on freehand sketches is unreliable** (junctions, gaps, crossings) | High | High | Junction/crossover logic + human-in-the-loop + abstention; G2 fallback to the guided "CircuitSight sheet" | G2 fails |
| R2 | **Polarity misread** (the failure the research flags) | High | High | Three-vote scheme with mirrored VLM vote; counterfactual simulation evidence; HITL at impact 1.0 | C04 dev recall < 0.7 |
| R3 | CPU training too slow / detector underperforms | Medium | Medium | Train overnight, reduce classes/size; hybrid YOLO + VLM-crop path (G1) | G1 fails |
| R4 | Sketch2Feedback benchmark unavailable or protocol mismatch | Medium | Low | Main results on D-CS; claim no head-to-head with paper K | Day 1 check |
| R5 | API model changes or price shifts mid-project | Medium | Medium | Provider-agnostic client; cache; record model IDs/dates; freeze for eval | Any API change |
| R6 | False error flags embarrass students / erode trust | Medium | High | Truth contract; "blame the ink" wording for perception issues; evidence shown on every card | Validator fail rate > 2% |
| R7 | Not enough drawers or sketches for D-CS | Medium | High | Schedule the drawing session on Day 5; offer snacks or credit; you draw a share yourself (grouped split keeps it fair) | < 100 sketches by Day 6 |
| R8 | Licence issue: Ultralytics AGPL-3.0 for a commercial product | Medium | Medium (startup) | Fine for an FYP; for commercial use evaluate the Ultralytics enterprise licence or swap in an Apache-licensed detector later (ADR-0002) | Before first paid pilot |
| R9 | Scope creep (FBDs, AC, breadboards) | High | Medium | Non-goals list; scope-cut order in [12](12-roadmap-30-days.md) | Any new feature request |
| R10 | Pilot logistics (academy schedules, exams) | Medium | Medium | Book the pilot in Week 1; online fallback with juniors | No booking by Day 10 |

## 2. Ethics approval and consent
- Ask your supervisor or department about the **ethics/IRB process before Day 5** (the drawing session) and before any pilot with school students.
- **Drawers (D-CS):** adult classmates; written consent; they draw circuits, not personal content. Photos are of paper only (no hands or faces, if possible).
- **Pilot students:** if any are under 18, get **parent/guardian consent plus student assent**, plus the institution's permission. The consent form covers: the purpose, what is collected (photos of drawings, typed claims, tutor chat), retention (30 days unless research consent), the right to withdraw, and the use of third-party AI APIs (name the providers).
- Research use of sketches is **opt-in** (`consent_research` flag). It defaults to off.

## 3. Privacy by design
- Pseudonymous student IDs; no names, emails or phone numbers in the product DB for v1 (the teacher keeps the mapping).
- EXIF stripped on upload (it removes GPS and device data).
- Images sent to VLMs are **crops of circuit symbols** only, never the full page, except in the B0 baseline during evaluation on consented/self-collected data.
- Retention: 30 days by default; a nightly deletion job; a deletion endpoint per student.
- LangSmith: hide raw inputs in prod; traces carry URIs, not image bytes.
- Pakistan context: check whether your university or academy partner has data-handling requirements. Treat minors' data with the strictest available standard regardless.

## 4. Pedagogical safety
- Never shame: wording rules in the verbalizer prompt (no "wrong!", no "obviously").
- No grading claims: CircuitSight gives **formative feedback**, not marks, in v1.
- Physical safety: the app reasons about circuits on paper. If a student describes building a mains-voltage circuit, the tutor responds with a fixed safety message and does not help.
- Over-reliance: hint levels delay answers, and the teacher dashboard shows reveal rates.

## 5. Honesty in claims (marketing and thesis)
- Report confidence intervals, abstention rates and failure cases alongside the headline numbers.
- Don't claim learning gains from the pilot; report usability (SUS) and qualitative feedback.
- Cite preprints as preprints.
