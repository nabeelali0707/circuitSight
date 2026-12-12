# B7 step 1: can we see the printed paper lines? (measurement only)

Plan (ChatGPT + DeepSeek consensus, advice not evidence): use the ruled/grid lattice only as a soft hint, never delete pixels.
Step 1 asks the first question: can the lattice (kind, spacing) be detected at all? No pipeline change was made.

Detector: `apps/api/app/perception/lattice.py` (darkness vs local paper, pen pixels masked, thin-line band-pass, row/column profile per page strip, FFT peak over median band power, median over 4 strips). Probe: `eval/paper_lattice_probe.py`.
Two earlier versions failed: raw darkness (shadows in plain photos looked like lines), autocorrelation (same).

## Results (threshold 22 was picked on the dev set, so the dev number is optimistic)
- 40 dev photos (paper labelled by eye): paper kind right on 38/40. Wrong: C109_P1 (plain, shadows, called grid), C4_P4 (ruled, called plain).
- 49 unseen v1-scope CGHD photos (no test drafters): 16 flagged, 33 plain. By eye, 6 of the 16 flags are false (grey shadowed plain photos d10_C109, d10_C113, one faint cyan). At least 3 ruled photos were missed (d1_C9_D2_P1/P4, d1_C5_D2_P3) and maybe 4 faint vertical-ruled ones (d26_C303_D2_*).
- 16 hand-checked ruled/grid photos copied to `data/lattice_probe/` (git-ignored, labels in `paper_labels.json`): lattice found on 13/16 = 81%, exact kind 12/16. Below the 0.90 bar.

## Verdict
Detection works on clear paper but is not reliable enough yet: misses on pale ruling, false alarms on shadow. Both mistakes cost little as a soft hint, but this was not yet tested on wire recall or false-wire pixels (the real step-1 thresholds), so the plan is not confirmed. Only 16 + 40 photos, one labeller, labels by eye.
Not done: spacing/phase accuracy (no ground truth), the pen-probability map, the query step.

## Step 1b: wire recall and false ink (`eval/wire_recall.py`, rows in `b7-wire-recall.json`)
Pixel ground truth exists only for synthetic scenes (5 drawings, 3 px pen at 1600 px wide, printed lines none/ruled/grid x 3 spacings x 2 grey levels x 2 widths, pen grey 60 or 110, 2 seeds; 20 plain, 240 ruled, 240 grid). recall = true pen skeleton pixels with ink within 2 px; false = ink pixels farther than 3 px from the pen, as a share of all ink. Bar from the plan: recall >= 0.90, false <= 0.02.

| Ink mask | Ruled recall / false | Grid recall / false |
|---|---|---|
| shipped preprocessing (baseline) | 1.00 / 0.80 | 1.00 / 0.90 |
| B2 gated dark filter | 1.00 / 0.78 | 1.00 / 0.90 |
| B2 stroke width | 0.82 / 0.76 | 0.87 / 0.87 |
| pen level from ink percentile (no guard) | 1.00 / 0.55 | 1.00 / 0.79 |
| pen level from the darkest 0.3% of the whole image | 1.00 / 0.22 | 1.00 / 0.23 |

Findings: (1) the shipped mask never loses wire here, but 80-90% of its ink on ruled/grid paper is printed line (plain paper: 0). Far above 0.02, so the plan is not met by the baseline. (2) Taking the pen level from the whole image, not from the ink, cut false ink to about 0.22 with no recall loss, the best of five. The ink percentile fails because on grid paper the ink is mostly line, so "the darkest fifth of ink" is line. (3) Still above 0.02 (p90 0.89).
Caveats: the pen is darker than the printed lines by construction, so recall 1.0 is optimistic. On real photos pen vs line colour has no fixed rule (my earlier check: C3 reversed). The B2 real-photo test showed pen-level filters delete thin wires. Real-photo wire recall is NOT measured: no pixel labels exist; it needs hand-traced wires on a few ruled/grid photos.
Verdict: stop condition (recall < 0.85) not hit; continue condition (false <= 0.02) not met. Nothing adopted.

## Step 1c: real photos, hand-traced wires (`eval/real_wire_recall.py`, rows in `b7-real-wire-recall.json`)
4 dev photos (3 ruled, 1 grid: d1_C3_D1_P1, d1_C3_D1_P3, d1_C4_D1_P1, d2_C16_D1_P1). Wire polylines in `eval/datasets/dev_wires/` were read by eye from a coordinate overlay (draft, one annotator, error about 8 px, so the match tolerance is 10 px); the overlay check shows them sitting on the drawn wires. recall = polyline samples (outside component boxes) with ink within 10 px; false = ink pixels (outside boxes and text) farther than 20 px from every wire.

| Photo | Baseline recall / false | Whole-image pen level recall / false |
|---|---|---|
| C3_P1 ruled | 1.00 / 0.68 | 1.00 / 0.22 |
| C3_P3 ruled | 1.00 / 0.45 | 1.00 / 0.31 |
| C4_P1 ruled | 1.00 / 0.66 | **0.84** / 0.60 |
| C16_P1 grid | 1.00 / 0.74 | 1.00 / 0.50 |

Findings: the shipped ink mask loses no wire on any of the four, so the stop condition (recall < 0.85) is not near; but 45-74% of its ink is not wire (printed lines mostly), far above the 0.02 bar. The whole-image pen filter lowers false ink to 0.22-0.60 but costs wire on one photo (C4_P1, recall 0.84, teal pen paler than the lines), the same colour problem as before. Not adopted.
Caveats: 4 photos, easy single-loop drawings, draft labels, generous 10 px tolerance, "false" also counts any unmasked text or symbol strokes outside boxes. Recall 1.0 only says the ink is there, not that the tracer joins it correctly.
Conclusion for step 1: recall is fine, false ink is the whole problem, and no simple colour rule removes it safely. Step 2 (scored connection candidates with a user query) should be about the *tracer* ignoring printed lines, not about cleaning the ink.
