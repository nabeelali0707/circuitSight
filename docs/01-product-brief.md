# 01 — Product Brief

## One-sentence hook
"Snap your hand-drawn circuit and CircuitSight simulates **your** drawing, not the textbook answer, then shows you exactly which component you wired wrong and why."

## The problem
Physics and electronics students draw circuits on paper constantly: homework, lab prep, exam answers. When their reasoning goes wrong, it usually goes wrong in the **drawing**: an LED drawn backwards, a missing ground, a source short-circuited, no current-limiting resistor, a claimed voltage that the drawn circuit can't produce.

Today nobody checks that drawing quickly:
- **Teachers and lab instructors** check by eye. In under-equipped labs one instructor supervises dozens of students, so most sketches never get individual feedback.
- **Simulators** (Tinkercad Circuits, Falstad) only simulate circuits you *rebuild inside the software*. They never see the student's own sketch, so they can't tell the student where *their* reasoning broke.
- **Photo-solver apps** (Photomath/Gauth-style, Maqsad's DoubtSolve) return a solution to the *problem*. They don't diagnose the student's own drawing.
- **General VLMs** (ChatGPT/Gemini on a photo) are unreliable on schematics. The research behind this project reports that they hallucinate source polarity and current direction, and score very low on student circuit-diagram feedback benchmarks (details in [02-research-foundation.md](02-research-foundation.md)).

## Users and buyers
| Role | Who | Job to be done | Pays? |
|---|---|---|---|
| Primary user | FSc / A-Level / O-Level physics students, ECAT aspirants, first-year EE students | "Tell me if my circuit is right and what I misunderstood, without just giving me the answer." | Indirectly (through academy or institution) or B2C subscription |
| Buyer #1 | Tutoring academies (Pakistan first) | Give every student individual feedback on circuit homework without more teachers | Yes, per-seat |
| Buyer #2 | University EE/physics lab coordinators | Pre-lab sketch verification, so students don't waste lab time on broken designs | Yes, per-course licence |
| Secondary | Teachers | Class-level view of which misconceptions are common this week | Included |

## The core value (what is "10x")
1. **It works on the student's own ink.** No re-entry into a simulator.
2. **The feedback is backed by a real simulation.** Every flag traces back to a checker result plus simulator numbers. Hover any message to see the evidence.
3. **It tutors instead of answering.** It names the misconception, asks one Socratic question, and re-verifies the redraw live.
4. **It is honest about uncertainty.** "I can't read this junction — is it connected?" beats a confident wrong answer.

## v1 scope (must ship in 30 days)
- **Input:** one photo (phone or webcam) of a hand-drawn DC schematic on plain or lightly-ruled paper, plus optional typed student claims ("V across R2 = 4 V", "LED is ON").
- **Components:** resistor, DC voltage source / battery, LED, diode, switch (open/closed), lamp, capacitor (treated as open in DC), ground, junction dot. Mapping to dataset classes is in [05-perception-pipeline.md](05-perception-pipeline.md).
- **Outputs:**
  - an overlay of detected components with confidence,
  - a clean redrawn schematic side by side with the sketch,
  - node voltages and branch currents (DC operating point),
  - a list of violations from the check catalogue,
  - constrained feedback text with evidence links,
  - one Socratic hint and a re-check loop,
  - a mastery update written to the log through MCP.
- **Interactivity:** a value slider on any resistor or source re-simulates live.
- **Teacher view:** class misconception heatmap (top violations by skill).

## Non-goals for v1 (explicitly cut)
- Free-body diagrams. The research shows end-to-end models do better there than grammar pipelines, so a different design would be needed. This is a v2 candidate.
- AC/transient analysis, transistors, op-amps, ICs, breadboard photos, live video of physical circuits.
- Reading handwritten student claims from the page (v1 uses a typed box; handwriting OCR of annotations is v2).
- Full LMS integrations beyond one MCP-connected target (mastery log, plus an optional Google Sheets/Classroom export).
- Urdu UI (v1 is English with simple language; Urdu strings are v1.1).

## Success criteria for the 30-day MVP
| Area | Criterion |
|---|---|
| Research | All pre-registered hypotheses evaluated, with confidence intervals ([11-evaluation-protocol.md](11-evaluation-protocol.md)) |
| Product | 10+ real students used it on their own sketches; at least 1 academy or lab instructor agrees to a pilot |
| Engineering | End-to-end p50 latency and cost per sketch are within the budgets in [15-observability-and-cost.md](15-observability-and-cost.md) |
| Demo | The 30-second demo ([18-demo-script.md](18-demo-script.md)) runs live without edits |

## Product principles
1. Evidence over eloquence.
2. Ask, don't assume.
3. Teach the concept, not the fix.
4. Fast enough to feel live. Show progress for every pipeline stage.
