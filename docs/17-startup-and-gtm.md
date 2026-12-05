# 17 — Startup and Go-To-Market

> Everything here is a **hypothesis to test**, not a measured fact. Replace the guesses with interview data in Weeks 3–4.

## 1. Positioning
"**Grammarly for circuit diagrams**, backed by a real simulator." It checks the student's own drawing, explains the physics, and never invents a mistake.

## 2. Market note (be careful with numbers)
The Stage-1 research cited Pakistan's MDCAT figures (PMDC: 140,071 registered candidates for 2025; roughly 22,000 medical seats). **Those figures describe the medical entry-test market and do not size CircuitSight's segment**: circuits are an FSc/A-Level physics, ECAT (engineering entry) and first-year EE topic. Before pitching, collect the relevant numbers yourself:
- FSc pre-engineering and A-Level physics enrolments (provincial boards, the Cambridge Pakistan office)
- ECAT/NUST NET applicant counts (published by UET/NUST)
- the number of EE/physics programmes and first-year intake (HEC data)

## 3. Ideal customer profiles (ranked)
| Rank | ICP | Pain | Why they pay | Buying process |
|---|---|---|---|---|
| 1 | **Tutoring academies** with physics batches (FSc / A-Level / ECAT prep) in Lahore, Karachi, Islamabad, Peshawar | Teachers can't give individual feedback on homework diagrams; parents want visible progress | A differentiator for enrolment; less teacher marking time | Owner decides; 1–3 week cycle; a pilot with one batch |
| 2 | **University EE/physics lab coordinators** (first-year labs) | Students arrive with broken circuit designs; lab time is wasted | Pre-lab verification + an analytics report | Department head / lab in-charge; semester-based |
| 3 | **Students (B2C)** preparing for exams | No one checks their practice diagrams at night | Instant, private feedback | App-store style; price-sensitive |
| 4 | **Global**: US/UK intro physics and EE courses | Same pain, higher willingness to pay | LMS integration (via MCP/LTI later) | Longer cycles; later |

## 4. Pricing hypotheses (to validate in interviews)
- **Academy seat licence:** a monthly per-student price, with a free pilot for one batch for 4 weeks. Test 2–3 price points in interviews rather than guessing now.
- **University course licence:** per course per semester, including the teacher dashboard + CSV/LMS export.
- **B2C freemium:** N free checks per week, a paid tier for unlimited checks + the tutor.
- **Cost floor:** the per-sketch API cost from [15](15-observability-and-cost.md) × expected checks per student per month. The price must clear that comfortably.

## 5. First 10 users (concrete plan)
1. **Your own university:** 2 first-year lab instructors (Week 1 email; ask for 15 minutes and show the Week-2 CLI output).
2. **3 academies:** walk in with a 60-second demo on your phone; offer a free 4-week pilot for one batch.
3. **5 student power users:** juniors in FSc/A-Level via your network; WhatsApp group onboarding; they get early access in exchange for feedback.
4. **Teacher communities:** Facebook/WhatsApp physics teacher groups. Post the 30-second demo video (with consent-clean footage).
5. **Interview script (5 questions):** how do you check students' circuit diagrams today; how long does it take; what errors are most common; what would make you trust an automated check; what would you pay / who pays?

## 6. Competition and differentiation
| Alternative | What it does | Gap CircuitSight fills |
|---|---|---|
| Tinkercad Circuits, Falstad | Simulate circuits built **in the software** | Never sees the student's own drawing; no misconception diagnosis |
| Photomath / Gauth-style, Maqsad DoubtSolve | Photo → solution to the problem | Solves the problem, doesn't diagnose the student's diagram; can hallucinate on schematics |
| ChatGPT/Gemini on a photo | General VLM reasoning | Research reports polarity/current-direction hallucinations and poor scores on student circuit diagrams; no evidence trail |
| Teacher by eye | Expert judgment | Doesn't scale to every student every night |

## 7. Moat (what compounds)
1. **A labelled dataset of real student sketches** with netlists, error types and human-in-the-loop confirmations (every confirmation is a label). Collect it with consent.
2. **The misconception taxonomy + check catalogue**, refined with teachers. It's domain IP.
3. **The trust brand**: "never invents an error" is verifiable, because every message has evidence.
4. **Distribution through academies**, which are sticky once integrated into weekly homework.

## 8. Expansion path
v2: free-body diagrams (different perception design), handwritten claim OCR, Urdu UI. v3: breadboard photos, logic gates (digital), AC phasors. Platform: the `circuit-sim-mcp` "circuit truth API" for other EdTech apps.

## 9. Metrics to report after the pilot
Weekly active students, checks per student per week, redraw-after-feedback rate, resolution rate per violation, teacher time saved (self-reported), and NPS/SUS.
