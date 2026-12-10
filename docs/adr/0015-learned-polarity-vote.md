# ADR-0015: learned polarity vote from CGHD rotation labels

**Status:** Accepted (2026-12-10). Evidence: `docs/research/polarity-learned.md`.

**Context:** Geometry polarity votes settle about a third of LED/diode/battery symbols and are wrong 2-5% of the time when they answer; polarized capacitors get no vote. Every unsettled symbol becomes a question to the student. CGHD stores each symbol's rotation, which gives an exact direction label for thousands of crops.

**Decision:**
1. Add a third voter, `learned`: a 0.42 M-parameter CNN on a 64 px axis-normalised crop, for LED, diode, battery and polarized capacitor (CPU, about 3 ms per symbol).
2. It decides alone at confidence >= 0.9 (`polarity_learned_accept`). If another accepted vote disagrees, the result is "unsure" and the student is asked: two readers disagreeing is never a silent pick (truth contract rule 3).
3. The model is optional: without `models/polarity_cnn.onnx` the geometry and VLM rules apply unchanged.
4. Training data is train split only; threshold chosen on val; test scored once.

**Consequences:** On held-out drafters (ground-truth boxes and axis) 90% answered, 0 of 1,496 wrong, against 34% answered and 43 wrong for geometry. The end-to-end error is not zero: a wrong axis from the tracer (5-8% of symbols) can produce a confident wrong answer for about 6.6% of those, roughly 0.5% of symbols (estimate). Check this on the real-photo set (D1/B6) before relying on it for the evaluation claims. Polarity for DC sources is not covered (no consistent label convention found).

**Alternatives:** VLM votes only (cost, latency, API); more geometry rules (kept wrong 2-5% in the first place); a bigger model (no need on this evidence).
