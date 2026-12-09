# Raising LED and diode accuracy: evidence and ranked options (2026-12-07)

Context: the first trained detector (`models/yolo26n_circuits.onnx`, SHA-256 `b12d00fe…7851`, see
`docs/devlog.md` 2026-12-07) fails Gate G1: LED recall 0.276, diode recall 0.629 (need 0.75).
The options already listed to the project owner were: (1) merge LED into diode and decide LED
later, (2) class weighting, (3) more epochs or data, (4) repair the ~224 skipped labels. This note
covers what the data says beyond those four. Nothing here touches `eval/preregistration.md` or the
test split; all numbers are on the val split (dev use only).

## What the measurements show

All numbers: the ONNX model on CPU over the 384 usable val images (96 images from drafter d29 are
dropped by Ultralytics because their labels fall outside the image; see "skipped labels" below),
a match is IoU ≥ 0.5, the decision threshold is 0.35 unless stated.

1. **Images are shrunk about 3x.** The median photo is ~2000 px on its long side and the model sees
   640 px. At 640, the median diode is 17–20 px and the smallest tenth is 10–12 px; an LED's
   emission arrows are only a few pixels.
2. **Diode recall falls with size:** 0.34 for diodes under 15 px (245 of 668 val diodes, 37%),
   0.75 at 15–30 px, 0.82 at 30 px or more.
3. **Most missed LEDs are found but under-confident, not confused.** Of 76 val LEDs: 22% correct,
   45% located but scored < 0.35 (median LED score 0.147), 14.5% called diode, 9% called other,
   7% have no box at all.
4. **79% of val LEDs are not v1-style LEDs.** Val LEDs come from only two drafters. 60 of 76
   (drafter d22) are the LED half of an optocoupler: a filled diode inside an IC box next to a
   phototransistor, with no emission arrows. CGHD labels them `diode.light_emitting` because of the
   part, not the symbol. ICs and transistors are out of v1 scope (CLAUDE.md). The other 16 (d21)
   are ordinary LEDs with arrows. Recall by drafter: d21 LEDs 0.44 (0.81 have an LED score
   ≥ 0.15), d22 LEDs 0.17. Diodes by drafter: d12 0.97, d21 0.80, d5 0.68, d22 0.41.
   **Correction (2026-12-08, ADR-0011):** this finding was wrong. A box-containment scan of CGHD with a visual check found that only 16 of d22's 60 val LEDs are inside an optocoupler/IC box; the rest are ordinary LEDs with arrows. Val has 60 in-scope LEDs, not 16. The 16 optocoupler LEDs (156 in all of CGHD) are now labelled `other`.
5. **Lower thresholds help diodes a little and LEDs barely.** Decoding each class from its own score:

   | class | t=0.35 | t=0.25 | t=0.15 |
   |---|---|---|---|
   | diode R / P | 0.62 / 0.84 | 0.68 / 0.78 | 0.74 / 0.70 |
   | LED R / P   | 0.28 / 0.31 | 0.37 / 0.24 | 0.46 / 0.18 |

   Even at 0.35, two of three predicted LEDs are wrong.
6. **Labels and image orientation agree.** 186 of 205 EXIF-rotated training images were checked:
   labels follow the rotated image, as Ultralytics reads it (1 doubtful). Not a source of error.
7. **Root cause of the skipped labels** (option 4): every dropped image comes from drafters d-1,
   d30 (train, 229 images, 50 LEDs, 152 diodes) and d29 (val, 96 images, 72 diodes). Their XML
   `<size>` does not match the real photo, and `convert_cghd.py` normalises by the XML size, giving
   coordinates up to 3.5. Normalising by the real image size (after EXIF rotation) would recover them.

## Ranked options (beyond the four above)

### 1. Train and run the detector at a higher resolution
Train at `imgsz` 1024 or 1280 instead of 640, or run 640 tiles over the full-resolution photo
(SAHI-style) and merge boxes. Evidence: findings 1–2; the size gradient in diode recall is the
largest single effect measured, and a third of val diodes sit in the worst bucket. Costs: about
2.5x (1024) to 4x (1280) the compute per photo on CPU, so measure latency against the budget in
`docs/15-observability-and-cost.md` before committing; training on a free T4 grows similarly
(about 6–10 h at 1280, still inside Kaggle's 30 h/week). Tiling keeps the model as is but its
objects are larger than in training, so it needs fine-tuning on tiles too. Expected: the biggest
diode gain; helps LED arrows become visible.

### 2. A second look at full resolution for every diode-family box
For each box the detector calls LED or diode (or where LED+diode scores are close), cut the crop
from the original photo, not the 640 image (about 3x more pixels), and decide LED vs diode there:
either a small crop classifier trained on CGHD crops (cheap on CPU), or the VLM crop reader that
already exists in `app/perception/readers.py`, asked about emission arrows and nearby labels
("LED", "D3 LED_Sm" are written next to symbols in the data). When the second look is unsure,
raise an ambiguity for the human-in-the-loop step (truth contract rule 3), never pick silently.
Evidence: findings 3 and 5; LED precision is only 0.31, so a verifier that can veto false LEDs is
worth more than a lower threshold. Relation to option (1): option (1) changes the training
classes; this keeps the detector and adds a verifier, and works with either.

### 3. Remove contradictory LED labels for v1
Arrowless optocoupler LEDs teach the model that "a filled diode is an LED", while the same drafter's
real diodes look identical. For v1, map LEDs that sit inside an IC/optocoupler to `other` (or drop
them) in training and evaluation, and check the train split for the same pattern. Evidence:
finding 4. This changes what Gate G1's LED recall measures, so it is a project-owner decision to
record in an ADR, not a change to make to pass the gate. Decided 2026-12-08: map to `other` (ADR-0011); val keeps
60 in-scope LEDs.

### 4. Fix the inference decoder so per-class thresholds can be tuned
`app/perception/detect.py` keeps only each box's top class and filters at `default_conf` (0.35)
before `per_class_conf` applies, so a class threshold can never be set below 0.35, and a box with
LED 0.30 / diode 0.32 is reported as a plain diode with no ambiguity. Decode each class from its
own score (or keep the top two classes), allow per-class thresholds below the default, and flag
LED-vs-diode ties as ambiguities. Evidence: finding 5 (diode recall 0.62 → 0.72 at precision 0.73
when tuned on dev). Small gain alone, but it is a prerequisite for tuning option 2 and any retrain.

### 5. Measure in a way that can be trusted
Val holds LEDs from 2 drafters and diodes from 4, so any change can look better or worse by
chance. Compare options with drafter-level cross-validation over the train + val drafters
(dev use only), report confidence intervals, and score LEDs separately for in-scope (arrowed) and
optocoupler cases. This does not raise accuracy by itself but keeps decisions from being tuned to
d22's handwriting.

## Status (2026-12-07)
Option 4 (decoder) and the converter size fix are implemented; see `docs/devlog.md`. The converter fix needs a reconvert and retrain before it changes any number. With the current model the decoder alone does not raise G1 recall (no per-class threshold is tuned yet); it adds LED/diode questions (18 on val, 8 of them where the detector's top class was wrong).

Retrain with the size fix (2026-12-08): all 480 val images now usable; mAP@0.5 0.505 → 0.522, LED recall 0.276 → 0.382, diode recall 0.629 → 0.614 (different val sets: the new one includes d29's 72 diodes). Gate G1 still fails. The findings in this note were measured on the first model and were not re-run on the new one.

1024 px retrain with ADR-0011 labels (2026-12-08): options 1 and 3 done. Diode recall 0.614 → 0.803 (G1 met), LED recall 0.382 → 0.567 (60 in-scope val LEDs; G1 not met), mAP@0.5 excluding `other` 0.515 → 0.676. Training ran all 80 epochs without early stopping. Remaining for LED: the full-resolution second look (option 2), per-class threshold tuning on dev (option 4 is in place), more epochs, and drafter-level cross-validation (option 5) since val LEDs come from few drafters.

Threshold tuning on dev (2026-12-08, 1024 px model): option 4's per-class thresholds now tuned. `led: 0.45` raises LED precision 0.525 → 0.681 at unchanged recall 0.533 (after the merge); diode stays at 0.35. No threshold gets LED recall to 0.75. Of the 28 misses, 11 are under-confident, 6 are circled LEDs called `other`, 5 are called diode, 2 other classes, 4 unfound. Circled LEDs (a symbol style missing or rare in training) are a new, specific lever; see `docs/devlog.md`.

Circled LEDs (2026-12-09): about 11 of 752 train LEDs are circled, so the model read a circled LED as a circled transistor (`other`). A retrain with 593 synthetic circled copies (ADR-0012) was worse: LED precision 0.525 → 0.308 at the same threshold, and the circled val LEDs moved from `other` to a confident `diode`. Not adopted; the full-resolution second look (option 2) is the next lever because it can ask when LED vs diode is unclear.

## Suggested order
Fix the decoder (4) and the converter's size normalisation (option 4 above) first, since both are
small, code-only and make every later run better measured. Then retrain at a higher resolution (1)
with the optocoupler decision (3) made, and add the full-resolution second look (2). Judge each step
with (5).

Analysis scripts used for these numbers were one-off and not committed; they ran the ONNX model with
`onnxruntime` on `data/cghd_yolo/images/val` with `ImageOps.exif_transpose`, matching at IoU ≥ 0.5.
