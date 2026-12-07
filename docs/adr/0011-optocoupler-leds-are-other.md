# ADR-0011: LEDs drawn inside an optocoupler or IC are labelled `other`

**Status:** Accepted (project owner, 2026-12-08)

**Context:** CGHD labels the LED half of an optocoupler `diode.light_emitting`. The label describes the part, not the symbol. That LED sits inside an `optocoupler` or `integrated_circuit` box, next to a phototransistor or triac. Optocouplers, ICs and transistors are out of v1 scope (ADR-0001), so a student's v1 circuit never contains one. These labels teach the detector that a diode symbol inside a chip outline is an LED. They also count towards Gate G1's LED recall, although the product will never need to find them.

A scan of CGHD v14 (2026-12-08) found 156 such LEDs (about 4% of all LED labels), in drafters 4, 8, 9, 11, 13, 15, 16, 17, 22, 26 and 30. We checked by eye: every LED box that is ≥ 80% inside an `optocoupler` or `integrated_circuit` box is an optocoupler LED. LEDs that are merely *near* such a box are ordinary LEDs with emission arrows (for example d15, d18, and d22's "LED1/LED2/D3"), so distance is not used. This corrects `docs/research/led-diode-accuracy.md` finding 4, which estimated from val images that 60 of 76 val LEDs (all of d22) were optocoupler LEDs. Only 16 of d22's 60 LEDs are.

**Decision:**
- In `training/convert_cghd.py`, a box named `diode.light_emitting` whose area is ≥ 80% inside a box named `optocoupler` or `integrated_circuit` in the same image is written as `other`, not `led`. The rule is data in `training/class_map.yaml` (`contained_remap`). It applies to all splits, so training, val and Gate G1 use the same definition.
- The manifest records how many boxes the rule changed (`contained_remapped`), so the count is auditable.
- The rule does not change v1 classes, their order, or the runtime pipeline.

**Consequences:**
- (+) Labels no longer contradict the v1 definition of an LED, and G1's LED recall measures only in-scope LEDs. Val now holds 60 LEDs, not 76.
- (+) The rule is explicit, counted, and reversible: delete the `contained_remap` entry and reconvert.
- (−) G1 LED numbers before and after this ADR are not comparable. The devlog records both.
- (−) An optocoupler LED drawn without its surrounding `optocoupler`/`integrated_circuit` box keeps its `led` label. The scan found none, but new CGHD versions should be re-scanned.
- Needs a reconvert and a retrain before it changes any model. `eval/preregistration.md` and the eval test split are not affected: they cover student photos, not CGHD.

**Alternatives considered:** drop these boxes entirely (leaves an unlabelled symbol inside the chip, which trains the model to treat it as background); keep them as LEDs (contradictory labels, and they count in G1); a distance-based rule (would relabel real LEDs).
