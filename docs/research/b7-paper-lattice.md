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

## Step 2: tracer ignores printed lines (`perception/ruling.py`, config `wires.ruling`)
Change of plan after step 1c: no ink-colour rule is safe, so the *tracer* drops printed lines by geometry. A long straight stroke (Hough on the skeleton, at least 30% of the long image side) that (a) runs at least 80 px outside the drawing region (all component boxes + 60 px) and (b) reaches the photo edge is paper, not wire (a wire loop ends at its own corner; a wire cannot run far past every component). A 7 px band along it is erased from the ink, except where a perpendicular stroke crosses it (ink on both sides), and except ink clearly thicker than the line itself (pen laid along the ruling). Soft: nothing else changes; thin pen exactly on a ruling is still ambiguous and left alone.

Dev-set result (40 draft-labelled photos; settings were chosen on this same set, so it is optimistic):
| | Before | After |
|---|---|---|
| GT boxes, exact | 31/40 (ruled 4/8, grid 0/4, plain 27/28) | **32/40** (ruled 5/8) |
| Full pipeline, exact | 24/40 | **27/40** |
| Full pipeline, relaxed | 30/40 | **33/40** |
| Silent wrong (relaxed) | 0 | 0 |
Grid paper did not improve (0/4 exact in GT mode; pair F1 unchanged 0.81): its lines are dashed and faint after binarisation, so Hough finds almost none. Lower Hough limits (min length 10-15%, gap 40-60) got ruled to 6/8 but cut grid pair F1 to 0.24-0.58 by erasing real wires, so the conservative setting stays. A first version that only asked "outside the drawing region" broke the synthetic LED loop (wires drawn far from the parts were erased); the photo-edge condition fixed it, with a test.
Still open: grid paper (needs the lattice spacing from `lattice.py` to rebuild dashed lines), the remaining ruled failure C4 (3 of 4 photos), and the "ask the user when a stroke could be ruling" query, not built (nothing so far needed it: every failure still raises a question).

## Step 3: grid paper (dashed lines) (`ruling.remove_dashes`, config `wires.dashes`)
Diagnosis first: on grid paper the printed lines binarise into thousands of thin dashes (about 2,000 thin pieces on each C16 photo, under 100 on most plain photos), the tracer bridged them (1,400-1,600 bridges per photo) and terminals attached to dashes instead of the wire. Hough did not find these lines, so lattice-spacing erasure was not needed.
Fix: when a page has at least 800 ink pieces that are thin everywhere (peak half-width <= 2.0 px), drop them. A pen stroke has some thicker part, so it survives, including its faint stretches. Pages with fewer pieces are untouched.
Dev result (same 40 photos, settings chosen on them): GT boxes grid 0/4 to 1/4 exact (pair F1 0.81 to 0.92), others unchanged; full pipeline exact 27 to 28, relaxed 33 to 34, grid 1/4 to 2/4; silent wrong 0. Wire recall on the hand-traced grid photo stays 1.00 and false ink drops from 0.74 to 0.37.
Caveats: only one grid drawing (C16, 4 photos) in the dev set, so the 800 and 2.0 limits are not validated on other grid paper; a page with a very faint pen on grid paper could lose strokes. Remaining C16 misses are mostly the D1 anode terminal (placed mid-box while the wire leaves lower) and the top wire of C1.

## Step 4: the diode anode terminal (strip search ignores crumbs)
Correction to step 3's guess: the D1 anode was not badly placed. The strip search (terminal to wire straight out of the box edge) refused to choose because a tiny leftover piece of a few pixels counted as a rival wire, and could even be picked itself. Now pieces under 20 skeleton pixels are neither a target nor a rival (test added, fails without the fix).
Dev result: GT boxes exact 33 to 34 of 40 (grid 1 to 2 of 4); full pipeline unchanged (28 exact, 34 relaxed); silent wrong 0.
