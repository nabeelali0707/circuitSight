# B4c: what the wire failures were, and what was fixed (2026-12-10)

Evidence set: the 15 photos that failed in B6 with ground-truth boxes. Method: draw the traced skeleton, terminals and bridges over each failing photo, then measure, for every pair of skeleton pieces that belong to one reference net, why they were not joined.

## Causes found
| Cause | Photos | Action |
|---|---|---|
| **A stroke ends right beside another wire** (corner or T drawn in one pen stroke). The old bridge rule needed the end to point at the other wire within 30 degrees; a stroke that stops 5 px away but runs along it was rejected (example: endpoint 5 px from a wire, angle cosine -0.16, limit 0.87). | C137, C3, C4 and others | **Fixed**: an endpoint within `wires.touch_px` (8 px, about 2 stroke widths) of another wire joins it at any angle. Further gaps still need a straight continuation. |
| **Faint pen**: part of a wire is lighter than the binarisation threshold and disappears (C113 P3: a 189 px stretch). | C113 P3 and similar | **Tried, not adopted** (below). |
| **Terminal sits off the wire** (a resistor end whose terminal point is 14+ px from the stroke; a switch drawn with a curved arm). | C136_D1 P3, C137 | Not fixed. A terminal-placement problem, not a tracing one. |
| **Ruled and grid paper lines** join or break wires. | C3, C4, C16 | Not fixed; B2 found no safe filter. |

## Result (same 40 photos, reference labels unchanged)
| | Before | After |
|---|---|---|
| Ground-truth boxes, exact | 25/40 (62.5%) | **28/40 (70%)** |
| Ground-truth boxes, pair F1 | 0.92 | 0.94 |
| Full pipeline, exact | 23/40 (57.5%) | **24/40 (60%)** |
| Full pipeline, relaxed | 26/40 | 27/40 |

By paper (GT mode): plain 21 to 24 of 28, ruled 4 of 8 (pair F1 0.86 to 0.91), grid 0 of 4. **These photos were also the ones I studied, so the gain is optimistic.** The check against over-fitting: `touch_px` from 6 to 16 px gives 27 to 28 of 40 (4 px gives 25), so the setting is not a knife edge. The tracer unit tests (all 375 plus 2 new ones) pass; the new test fails with the rule off.

## Tried and rejected: hysteresis binarisation
Keeping faint pen (a looser Sauvola threshold) only where it touches solid ink recovers the faint wire in C113 P3 but also pulls paper lines into the ink: GT exact 27/40 at k=0.1 and 29/40 at k=0.13 (28 without it), and grid-paper pair F1 fell from 0.81 to about 0.55. The gain is within noise and grid gets clearly worse, so it was reverted.

## Calibration note
Photos that are wrong while asking nothing: 3 before, 5 after in the full pipeline. Three are a polarized capacitor read as a plain one (correct under the relaxed score); two (C137_D2 P1 and P2) have a duplicate capacitor box from the detector. Those two used to raise a "dangling wire" question because the wire was not joined; the fix joined it correctly and exposed the duplicate box, which nothing flags. A check for two overlapping boxes of one kind is the obvious next guard.

## Follow-up: duplicate capacitor boxes (2026-12-11)
The two silent failures were one symbol detected twice: `capacitor` and `capacitor_polarized` both fired at 0.68 on the same drawing, giving two components. Added `detect.dedupe_families: [[capacitor, capacitor_polarized]]` (merge to one box, the loser kept as runner-up; no second-look floor, which stays LED/diode only). Full pipeline, same 40 photos: relaxed matches 27 to **30/40**, pair F1 0.92 to **0.94**; strict exact stays 24/40 because the remaining misses are plain-vs-polarized capacitor labels (all six C137 photos have a fully correct netlist, pair F1 1.0, and are counted right under the relaxed score). Those six still ask nothing about the capacitor type; in DC both are open circuits, so it does not change the simulation, but the label is shown to the student.

## Next
Terminal placement for switches and resistor ends; polarity for DC sources and capacitors. (Done above: duplicate-box check.) Old list: terminal placement for switches and resistor ends; polarity for DC sources and capacitors (these are the only polarity questions raised).

## Follow-up: terminal placement (2026-12-11)
Across the 40 photos 9 of 320 terminals were unattached (14 to 30 px from any wire) and 7 more attached only at 9 to 14 px. The crops show why: a terminal point is a guess at the middle of a box edge, but the wire often leaves the symbol at a corner (a resistor zigzag whose tail is 15 to 25 px off-centre; an LED lead 30 px below the guess).

Fix (`wires._strip_attach`, config `wires.strip_reach_px: 32`): a terminal with no wire within `attach_px` now looks in the strip straight out of its box edge (as wide as the box, up to 32 px beyond it) and attaches to the nearest wire there. If pieces that are not yet one net are within 6 px of equally near, it attaches to nothing, so the end stays "dangling" and the student is asked.

| | Before | After |
|---|---|---|
| Ground-truth boxes, exact | 28/40 | **31/40 (77.5%)** |
| Ground-truth boxes, pair F1 | 0.94 | 0.96 |
| Full pipeline, exact / relaxed | 24 / 30 | 24 / 30 (no change) |

Reach 20, 32 and 45 px all give 31/40, so the value is not a knife edge. The three photos that gain already passed in the full pipeline, because the detector boxes differ from the ground-truth boxes, so the full pipeline did not improve on these photos. Every photo that still fails the relaxed score asks at least one question (no silent failures). Three new tests (one fails with the feature off).
