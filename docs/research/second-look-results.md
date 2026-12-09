# Second look at LED/diode: results (STATUS step B1, 2026-12-09)

**Verdict (corrected later on 2026-12-09): adopt as an ask-only policy.** First reading: counting every low-score candidate as an auto-accepted LED meets the 0.75 target only with about four times the false LEDs, so it looked unusable. Second reading, the design ADR-0013 actually describes: auto-accept only detector-confident and classifier-confident calls, and turn every other candidate that the classifier does not reject into a question to the student. See the last section for the numbers. Val has only 60 LEDs from about 15 drawings, so differences of two or three LEDs are noise.

## What was built
- `training/second_look_crops.py`: full-resolution crops (96 px square, 25% padding) from the upright original CGHD photos, with the same drafter split as the detector. Test crops were written but never read.
- `training/second_look_train.py`: a 0.42 M-parameter CNN, CPU only, last epoch kept (no epoch picked on val).
- `training/second_look_eval/`: `collect_val_detections.py` caches the detector's raw val proposals; `score_second_look.py` scores the classifier on them (duplicates removed; one outcome per ground-truth LED).

## Results (val, 60 LEDs, 740 diodes)

**2-class (LED vs diode), 16 epochs, 24 min on CPU, on exact ground-truth boxes:**
- Plain 0.5 cut-off: 56/60 LEDs right; 40/740 diodes called LED.
- Ask band 0.3–0.7: 53 right, 7 asked, 0 wrong; 22/740 diodes still called LED.

**3-class (LED / diode / none), 12 epochs, 41 min on CPU, on the detector's own proposals.** `gate` is the minimum detector score for a proposal to be considered. The detector alone (LED threshold 0.45) finds 32/60 LEDs with about 15 false LEDs.

| gate | ask band | LEDs called LED | asked | called diode | no proposal | false LED calls (non-LED boxes + diodes) |
|---|---|---|---|---|---|---|
| 0.45 | ±0.15 | 30 | 4 | 2 | 24 | 9 + 7 = 16 |
| 0.25 | ±0.15 | 33 | 4 | 2 | 21 | 19 + 9 = 28 |
| 0.15 | ±0.15 | 35 | 5 | 3 | 17 | 30 + 11 = 41 |
| 0.05 | ±0.15 | 40 | 6 | 3 | 11 | 48 + 11 = 59 |

## Reading
1. **LEDs right-or-asked** goes from 0.53 (detector) to 0.57 at gate 0.45, 0.62 at 0.25, 0.67 at 0.15 and **0.77 at 0.05**. Only the 0.05 setting meets the 0.75 target in ADR-0013, and it does so with 59 false LED calls (the detector alone: about 15) and 82 questions on false boxes, which would put phantom components into netlists.
2. **Precision does not improve for free.** At gate 0.45 false LED calls are about the same as the detector alone (16 vs about 15). Each step down in gate buys a few LEDs and costs many false ones, which become phantom components (a netlist error).
3. **The "none" class helps only a little.** It rejects part of the false boxes, but many survive with a confident LED or diode call.
4. **Ceiling.** Even at the lowest gate 11–12 LEDs get no LED/diode proposal: 6 circled LEDs called `other` with score 0.8–0.9, 4 with no box at all, 2 others. So the second look alone cannot exceed about 0.80, and not with usable precision.

## What this means
- The remaining LED gap is mostly a detection problem (small, circled, or unseen LEDs), not a LED-vs-diode reading problem.
- The classifier does read LED vs diode well when the box is right (see the 2-class numbers above). Its value is as an optional LED/diode referee on boxes the detector already trusts, not as a recall booster.
- Real progress on LED recall needs more LED examples drawn the way students draw them (step D1) or a detector change with evidence behind it. Neither is a retrain-and-hope.

## Ask-only policy (the design in ADR-0013)

Auto-accept a candidate only if the detector score is at least 0.45 and the classifier is confident (LED or diode by more than 0.15 over 0.5). A candidate the classifier rejects as `none` is dropped. Every other candidate with a detector score above the floor becomes a question ("Is this an LED, a diode, or neither?"). Measured on the same 480 val photos:

| floor | LEDs right or asked | questions per photo | false LEDs auto-accepted (non-LED boxes + diodes) |
|---|---|---|---|
| detector alone | 0.53 | none added | about 15 |
| 0.45 | 0.57 (34/60) | 0.09 | 9 + 7 = 16 |
| 0.25 | 0.62 (37/60) | 0.24 | 16 |
| 0.15 | 0.68 (41/60) | 0.34 | 16 |
| 0.05 | **0.78 (47/60)** | 0.52 | 16 |

- At floor 0.05 the 0.75 target is met with no more auto-accepted false LEDs than the detector alone, for 0.52 questions per photo (the budget in ADR-0013 is 1).
- The cost is efficiency: of the 248 questions, 17 recover a missed LED, about 100 are on real diodes with a low score, and about 130 are on boxes that are not LEDs. Raising the detector's accept threshold for diodes (the detector's own diode floor is 0.35) would remove most of the diode questions. That tuning is not done.
- Still unreachable: the 11–12 LEDs with no proposal (circled, no box).
- Caveats: 60 LEDs from about 15 drawings; thresholds were chosen by looking at this same val set, so the 0.78 is optimistic. The real photo test set (D1) is the fair check.
