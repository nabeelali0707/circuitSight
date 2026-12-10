# B3: learned polarity predictor (2026-12-10)

**Question.** The geometry votes settle LED/diode/battery polarity for only about a third of symbols. Can a small model trained on CGHD's rotation labels do better, safely?

## Data
CGHD stores each symbol's rotation in degrees. Checked by eye on diodes, LEDs, batteries and polarized capacitors: at 0 the diode points right (cathode right) and the battery has "+" on the left; 90 turns the symbol counter-clockwise. So the cathode / negative side, in the pipeline's axis-normalised crop (a vertical symbol is transposed), is right at 0 and 270 and left at 90 and 180. Symbols within 20 degrees of a multiple of 90 are kept. Drafter split as ADR-0014 (explicit `split_drafters`).

| Split | LED | Diode | Battery | Polarized cap | Total |
|---|---|---|---|---|---|
| train | 584 | 1,451 | 449 | 1,020 | 3,504 |
| val (7 drafters) | 140 | 618 | 94 | 440 | 1,292 |
| test (5 drafters) | 236 | 681 | 119 | 460 | 1,496 |

`training/polarity_crops.py` (export; shrinks each photo to 1600 px and binarises with the app's own functions, so the geometry baseline sees what the app sees), `training/polarity_train.py` (train and score), `training/export_polarity.py` (ONNX).

## Model
The same 0.42 M-parameter CNN as the second look, on a 64 px axis-normalised RGB crop, two classes (cathode left / right). Augmentation uses the symmetry of the task: horizontal flip swaps the label, vertical flip keeps it. Test-time: average with the mirrored crop. 40 epochs on CPU took 28 minutes (measured).

## Results (ground-truth boxes and axis; only the polarity decision is compared)

| Held-out test drafters (1,496 symbols) | Geometry (accept 0.9) | Learned (conf >= 0.9) |
|---|---|---|
| Answered | 34% | **90%** |
| Wrong answers | 43 (2.9%) | **0** |
| Asked the student | 66% | 10% |

Val (1,292 symbols): geometry answered 37% with 21 wrong; learned at 0.9 answered 90% with 0 wrong. Per class on test at 0.9: LED 85% answered, diode 99%, battery 85%, polarized capacitor 80% (geometry cannot read polarized capacitors at all), all with 0 wrong. The 0.9 threshold was fixed on val; the test split was scored once, afterwards, and nothing was tuned on it.

## What this does not show
* **Boxes and axis were ground truth.** In the app the tracer picks the axis, and it picks wrongly for 8% of val symbols (5% on test). A crop turned 90 degrees still gets a confident answer (conf >= 0.9) for 6.6% of such crops, so about 0.5% of symbols could get a confident wrong polarity from this cause (estimate from a proxy, not measured end to end).
* **Detector boxes are looser than ground truth.** Not measured.
* Symbols more than 20 degrees from axis-aligned were left out.
* Drawn by CGHD's 30 drafters on white paper; real student photos (D1) may differ.

## Wired into the pipeline
`app/perception/learned_polarity.py`; `polarity.decide` lets a learned vote at confidence >= `polarity_learned_accept` (0.9) decide alone, but two accepted readers that disagree become a question to the student. On 40 val photos run through detector, tracer and polarity, polarity questions fell from 71 to 26 (settled symbols 42 to 87), at 12 ms per photo. Without `models/polarity_cnn.onnx` the app behaves as before.
