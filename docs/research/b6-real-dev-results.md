# B6: netlist exact-match on the real-photo dev set (2026-12-10)

Scorer: `eval/real_dev.py` (`uv run python -m eval.real_dev --mode gt|full`; raw rows in `b6-gt.json`, `b6-full.json`; 9 scorer tests). Reference: the 40 draft netlists from B5a. Nothing is asked of a student here: where the pipeline is unsure it keeps its best guess and the photo is counted as "asked".

**Exact** = the predicted and reference netlists are the same graph (components by kind, nets as nodes; for diodes, LEDs and sources the terminal role must match; other parts are symmetric, so swapped ends and renamed ids do not matter). **Relaxed** also treats battery = DC source and polarized = plain capacitor. **Pairs** = F1 over pairs of connected terminals.

## Results (40 photos, 11 drawings)

| | Exact | Relaxed | Pairs F1 | Notes |
|---|---|---|---|---|
| GT mode (CGHD boxes and classes instead of the detector; isolates wires + polarity) | **25/40 = 62.5%** (95% CI 47 to 76) | 25/40 | 0.92 | dev tier 10/16, tracer tier 15/24 |
| Full pipeline (page warp, detector, second look, polarity, wires) | **23/40 = 57.5%** (95% CI 42 to 71) | 26/40 = 65% | 0.91 | 1 photo returned "needs retake" (a symbol it does not support); median 0.8 s per photo |

By paper (full pipeline): plain 20/28, ruled 3/8, grid 0/4. In GT mode: plain 21/28, ruled 4/8, grid 0/4.

## What the failures are
* **Every failure in GT mode is a wire-structure error** (a net missing or merged): 15 of 40. None is a polarity error. Typical: a wire end that never reaches a terminal (series loop with the resistor cut off), or three parallel resistors split into two nets at a junction.
* **The pipeline said so**: all 15 failing photos had at least one "dangling wire" question. In the full pipeline 13 of 16 failures asked at least one question; the other 3 are not netlist errors but a polarized capacitor read as a plain one (relaxed score counts them as right).
* **Detection errors are rare on these easy photos**: 3 of 39 photos had an extra component (a capacitor drawn as two boxes), none missed or mislabelled. Both modes agree on 22 photos; GT only 3; full only 1.
* **Polarity questions come from two kinds only** (counted in GT mode): DC sources, 20 photos, and polarized capacitors, 8 photos. Batteries, diodes and LEDs never triggered one. DC sources are left out of the learned vote (B3 found no consistent label convention), and the capacitor vote stays under its 0.9 threshold on these crops. None of these caused a wrong answer here, but almost every photo (37 of 40) asks something. Photos with no question at all: 3 in GT mode, 7 in full mode.

## Gate G2 (exact match >= 50% on clean dev sketches)
The point estimate meets it (57.5% full, 62.5% GT). This is **not** an established pass: the confidence interval reaches 42%; the labels are one annotator's draft; the set is 9 easy circuits (3 to 6 components) and 24 of the 40 photos are from drafters the detector and polarity model trained on (tracer tier; the dev tier alone is 9/16 = 56% full). Treat it as "no evidence of failing", to be confirmed on D-CS photos.

## Paper
Ruled and grid photos do worse (ruled 3/8, grid 0/4, versus plain 20/28), but the comparison is confounded: the ruled circuits include a three-way junction (C4) and the grid photo is the largest circuit (6 parts, a switch, an LED and a capacitor); with 12 photos in 5 drawings it cannot separate the paper from the drawing. It does not contradict B2 (grid costs matches on synthetic drawings) but does not confirm it either.

## What this points to next
* **B4c (wires)**: the failing photos are the evidence set. Three recurring causes to examine: wire ends that stop short of a terminal, junction splits on multi-way nodes, and wires that run close to a component box. The list per photo is in the JSON rows (`unattached`, `question_kinds`).
* **Polarity for DC sources and polarized capacitors**: they are the only kinds that trigger polarity questions; extend the learned vote (needs a label convention for sources) or read the "+" mark.
* **More and harder reference photos** (D1): this set cannot tell a 60% pipeline from an 80% one.
