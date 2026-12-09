# ADR-0013: Gate G1 failed on LED recall: take the hybrid path with a second look at look-alike symbols

**Status:** Accepted (2026-12-09). **Outcome (same day): the local classifier was built and measured. Auto-accepting low-score calls does not work, but the ask-only policy decided here reaches 0.78 LEDs right-or-asked at 0.52 questions per photo on val (optimistic: thresholds chosen on val). See `docs/research/second-look-results.md`. Wiring it in is STATUS step B1b.** This is the G1 fallback that `docs/12-roadmap-30-days.md` defines in advance. The project owner asked for it to be recorded (STATUS.md step A1).

**Context:** Gate G1 needs mAP@0.5 excluding `other` ≥ 0.60 and LED and diode recall ≥ 0.75. The best detector (`0e5f260a`, 1024 px; devlog 2026-12-08) reaches mAP 0.676 and diode recall 0.803 (Ultralytics) / 0.776 (our decoder). LED recall is 0.567 (Ultralytics) / 0.533 (our decoder at LED 0.45). G1 fails on LED only.

What we tried:
- Threshold tuning: halves the false LEDs but cannot raise recall; even a threshold of 0.05 reaches only 0.683.
- Circled-symbol augmentation (ADR-0012): made LED precision worse.

The 28 missed val LEDs break down as:
- 11 found but scored too low
- 6 circled LEDs called `other`
- 5 called diode
- 2 called another class
- 4 with no box

The same look-alike problem shows up in other pairs:
- polarized vs plain capacitor: 74 of 176 misses are called plain
- battery vs capacitor: 11 misses

The roadmap rule says: if G1 fails, take the hybrid path (YOLO proposals plus a crop check, `docs/05` §2.3 step 2) and keep improving the detector only where there is evidence. A related-work review (STATUS.md section 7) found no project that solves LED vs diode, so there is nothing to copy. One recent paper (Wang et al., Sensors 2026) uses a second-stage image classifier to refine look-alike subtypes after detection, which supports this design.

**Decision:**
1. **The detector stays YOLO26n** (`0e5f260a`, per-class thresholds as tuned). No more retrains are planned. One is reopened only if the second look leaves a class clearly short on dev.
2. **A second look runs on every look-alike family proposal, not on every box:**
   - led/diode
   - capacitor_polarized/capacitor
   - battery/capacitor

   It also covers family proposals scored below the class threshold, down to a floor tuned on dev (expected about 0.15), because 11 of the 28 missed LEDs were found but scored too low.
3. **The second look works on a crop of the original photo**, which has about 2–3 times the pixels the detector sees. That keeps LED arrows, "+" signs and plate lengths visible.
4. **Order of judges:**
   1. A small local crop classifier, trained on full-resolution CGHD crops of the train split only. It runs on CPU and needs no API key.
   2. If it is unsure, the existing VLM crop reader (`app/perception/readers.py`, structured output).
   3. If both are unsure or disagree, an `Ambiguity(kind="component_class")` question to the student, as today.

   The system never picks silently (ADR-0004; CLAUDE.md rules 3 and 4).
5. **This departs from `docs/05` §2.3**, which says the hybrid step "needs no training" and uses a VLM for every crop. The local classifier comes first because it is free per photo, runs offline, can be evaluated deterministically on dev, and keeps most crops off third-party APIs. Only crops of the drawing go to a VLM, never whole photos with faces or names (CLAUDE.md rule 7).
6. **Success on dev (val split only), judged against the detector alone:**
   - **Primary measure:** the share of in-scope LEDs that end up either correct or asked. Target ≥ 0.75, which is G1's LED bar restated for a system that may ask.
   - **Wrong final calls**, meaning confident and wrong (not asked), must go down for every family.
   - **Questions:** no more than one look-alike question per sketch on average. `max_questions` is 3 in total.
   - Report the circled-symbol subset separately.

**Consequences:**
- (+) Works with the current model, and targets the measured failure modes (small detail lost at detector resolution, under-confident LEDs, look-alike pairs).
- (+) The answer to a confusion is a question to the student, not a wrong verdict. This is the same "ask" mechanism the product already has.
- (−) More work per photo: one classifier pass per family box (cheap on CPU), and VLM calls for the unsure ones (cost and latency, tracked in `docs/15`).
- (−) A new trained component to version and evaluate. Its training uses CGHD train only; val stays the dev measure, and the eval test split is untouched.
- (−) Detection misses with no box (4 of 28 LEDs) are not helped. DC source (8% found) and switch (42% found) are mainly detection misses, so they are out of scope here and need their own plan (STATUS.md backlog).
- `eval/preregistration.md` is not affected; it is still a draft.

**Alternatives considered:**
- VLM on every crop (the original §2.3 wording): highest cost and latency, depends on the network, and is hard to evaluate deterministically.
- Merge LED into diode and decide LED later: loses the LED checks (forward voltage, current limit) that v1 needs.
- Keep retraining: each run took 3 h 18 min on Kaggle (measured, 1024 px, 80 epochs) plus a queue wait we never measured; the last one went backwards; val cannot separate small gains.
- VLM detection on tiles (§2.3 step 3): least reliable; kept as a documented last resort.
