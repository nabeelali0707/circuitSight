# ADR-0012: Synthetic circled LED/diode copies in the training split

**Status:** Tried, not adopted (2026-12-09). Accepted for a trial retrain by the project owner on 2026-12-08; the result was worse than the model without it. The code stays, switched off in `training/class_map.yaml`.

**Context:** The 1024 px detector (`0e5f260a`) misses 28 of 60 val LEDs at the tuned threshold. Six of the misses are LEDs drawn inside a circle, all from one d22 drawing. The detector calls them `other` with scores of 0.81–0.90. A circle around a diode or LED is an accepted optional form in UK school symbol sheets, so students may draw one. A Hough-circle scan of CGHD v14 train found only about 11 circled LEDs, from 3 drawings, out of 752; we confirmed them by eye on a contact sheet. CGHD's circled symbols are mostly transistors, which map to `other`. The model has therefore learned "symbol in a circle → `other`". No other public dataset of hand-drawn circled LEDs is available to us, and student photos must not be used for training (CLAUDE.md rule 7).

**Decision:**
- `training/circled_copies.py` runs inside `convert_cghd.py` after the split. It writes one extra copy of every train image that has an LED (443), plus 150 seeded train images that have a diode but no LED.
- In each copy, every `led`/`diode` box is circled with probability 0.5, and at least one box is always circled. The circle is hand-drawn-looking: a slightly elliptical, wobbly, sometimes not quite closed line in the image's own ink colour and stroke width. Its radius is 1.1–1.3 × half the box size. The circled box grows to include the circle, as CGHD labels circled symbols.
- Seed: the global seed (`config/seeds.yaml`). Settings: `circled_copies` in `training/class_map.yaml` (version 2).
- Counts are recorded in the manifest (`circled_copies`): 593 images, 485 LEDs and 516 diodes circled. `images_per_split` still counts originals only.
- Copies are saved with EXIF rotation already applied and no EXIF data, because labels follow the rotated image.
- **Train split only.** Val and test are never changed, so dev numbers still measure real drawings only.

**Consequences:**
- (+) The model sees LEDs and diodes inside circles about 1,000 times instead of about 11.
- (+) LED images appear twice per epoch, which also oversamples the rarest symbol class (752 LEDs against 10,067 resistors).
- (+) Explicit, counted, seeded and reversible: delete the `circled_copies` entry and reconvert.
- (−) Synthetic circles are cleaner than real ones. Val has only one circled-LED drawing (photographed 6 times), so the evidence that this helps will be thin. Report the circled val LEDs separately from the rest.
- (−) An epoch has 27% more images, so an 80-epoch run takes about 3.6 h of training on a Kaggle T4 (was 2.84 h).
- (−) A circle sometimes crosses an LED's arrows. Real drawings do this too.
- Needs a reconvert and a retrain before it changes any model. `eval/preregistration.md` and the eval test split are not affected.

**Alternatives considered:**
- Oversample only the 3 real circled-LED drawings: too few drawings to generalise.
- Copy-paste real circled crops: same problem.
- Collect new circled drawings: not possible within the timeline, and photos of students' drawings must not be used for training.
- Treat circled LEDs at runtime with the VLM second look: still a valid later step, but it does not fix the detector's confident `other` call.

## Result (2026-12-09)

Trained at 1024 px, 80 epochs, with 593 circled copies (Kaggle version 2, ONNX `0fca6c6e…b725`), against the model without them (`0e5f260a…37b8`). Val, real decoder, LED and diode at 0.35:

| | without copies | with copies |
|---|---|---|
| LED recall / precision | 0.533 / 0.525 | 0.550 / 0.308 (74 false LEDs, was 29) |
| diode recall / precision | 0.776 / 0.893 | 0.765 / 0.884 |
| LED AP@0.5 (Ultralytics) | 0.548 | 0.361 |
| mAP@0.5 excluding `other` | 0.676 | 0.660 |

At LED 0.45 the old model has precision 0.681 at recall 0.533; the new one 0.355 at 0.550. The 8 circled val LEDs (one drawing, six photos plus two not found) moved from `other` (6) to `diode` (6, scores 0.44–0.87, LED score about 0.01): confidently wrong in a new way. 33 of the 74 false LEDs sit on `other` symbols (circled transistors and similar), 22 on diodes.

**Reading:** the copies made "a circle around a triangle" mean LED or diode, but CGHD's real circled symbols are mostly other parts, and the 1,001 synthetic circled boxes outnumber them. The model needs circled negatives too, or far fewer copies. The val evidence for circled LEDs is one arrowless drawing, which is ambiguous even to a person, so a retrain cannot show a gain there. No further variant was run: each costs about 4 h of GPU time and the val data cannot tell them apart.
