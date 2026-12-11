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
