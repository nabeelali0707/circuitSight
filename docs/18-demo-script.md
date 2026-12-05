# 18 — Demo Scripts

## A. The 30-second "wow" (portfolio, LinkedIn, pitch opener)
**Prep:**
- A hand-drawn circuit on paper: a 9 V battery → R1 (1 kΩ) → an LED drawn **reversed** → back to the battery. A typed claim reads "LED is ON".
- Good light; phone on a stand; screen recording plus a hand-held camera shot for the cutaway.

| Time | Screen | Voice-over / caption |
|---|---|---|
| 0–3 s | Phone points at the paper; page outline locks green | "A student drew this circuit and says the LED lights up." |
| 3–6 s | Tap **Check**; the progress rail ticks: Read → Detect → Trace → Simulate | — |
| 6–11 s | Boxes pop on the battery, resistor and LED; nets light up in colour; the clean schematic draws itself beside the sketch | "It reads *their* drawing, not a textbook one." |
| 11–16 s | A red pulse on the LED; node voltages appear; a card: "The LED blocks current — 0 mA flows" | "Then it actually simulates it." |
| 16–21 s | Tap **Evidence**: "As drawn: 0.0 mA · If flipped: about 7 mA" (show whatever the simulator really outputs) | "Every message is backed by a simulation, never a guess." |
| 21–26 s | The tutor asks: "Which side of an LED must be at higher voltage?" The student redraws; the camera re-checks; a green tick | "It teaches instead of giving the answer." |
| 26–30 s | Teacher dashboard: the `diode_polarity` cell turns from red to amber | "And the teacher sees which ideas the class is missing." |

**Rule:** the numbers on screen must be whatever the system really computes. Don't edit them in post.

## B. 3-minute technical demo (FYP defence, investor deep-dive)
1. **Problem (20 s):** the slide with VLM failure modes (paper K's near-zero end-to-end circuit F1; paper L's polarity hallucination).
2. **Live run (60 s):** demo A, slower. Open the LangSmith trace and show the nodes, timings and the polarity votes (geometry, VLM, mirrored VLM).
3. **Uncertainty (30 s):** a sketch with an X-crossing and no dot → the confirmation sheet asks "connected or crossing?" → the answer changes the netlist → the result changes. "It asks instead of guessing."
4. **Truth contract (20 s):** show a raw LLM output that invented an error, the validator rejecting it, and the template fallback. Show the ablation number for how often this happens.
5. **Results (30 s):** the H1/H2/H3 table with confidence intervals and the risk–coverage curve. Show one honest failure case.
6. **Agentic reach (20 s):** Claude Desktop with `circuit-sim-mcp`: "Make 3 warm-up questions on the class's weakest skill and verify each answer." Claude calls `get_class_summary` and `check_circuit`.

## C. Demo-day checklist
- [ ] 3 rehearsed sketches (reversed LED, shorted battery, correct voltage divider) + 1 tricky sketch for the human-in-the-loop moment
- [ ] Offline fallback: a recorded video + cached responses mode (`APP_ENV=demo` replays cached LLM outputs)
- [ ] Phone charged, hotspot ready, API warm (hit `/healthz` 5 minutes before)
- [ ] LangSmith project open in a tab; teacher dashboard pre-seeded with pilot data (consented)
