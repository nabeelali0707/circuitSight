# LED recall: research and plan (2026-12-09)

Goal: at least 75% of LEDs found (gate G1), or at least "found or asked" with few questions.
Today: the detector alone finds 53% of the 60 val LEDs.

Sources used: web search, Ultralytics docs (checked), the CGHD Zenodo record (checked), and two chatbots (ChatGPT and DeepSeek, both asked the same question with no personal data). Chatbot claims were only used after checking them or testing them on our data.

## 1. Facts found today

| Fact | How we know |
|---|---|
| All 60 val LEDs come from only **2 people** (drafter 22: 44, drafter 21: 16). Our LED score measures 2 handwriting styles. | counted in our labels |
| The CGHD "test" part has **244 LEDs from 5 other people**. We never train on them. Train has 752 LEDs from 19 people. | counted in our labels |
| Val LEDs are small: half are under 47 px on their long side at 1024 px input (train: 62 px). | measured |
| CGHD v16 (Oct 2025) exists; it adds only 96 photos (about one person) over our v14. Download is 4.9 GB. | Zenodo record 17469897 |
| Ultralytics has a class-weighting setting, `cls_pw` (0 = off, 1 = full inverse frequency). | Ultralytics docs |
| Ultralytics `copy_paste` does not work for plain box detection (needs polygons). | Ultralytics docs |
| Sending the detector's confident `other` boxes to the LED classifier recovers **0** circled LEDs. | tested on val |

## 2. Things we tested today without retraining (val, 480 photos)

| Method | LEDs found automatically | LEDs found or asked | Questions per photo | Wrong LEDs accepted | Extra time per photo |
|---|---|---|---|---|---|
| Detector alone | 32 | 0.53 | 0 | about 15 | 0 |
| Second look, ask when unsure | 30 | **0.78** | 0.52 | 16 | small |
| Detector on 2 overlapping halves + full photo | 42 (at 0.45) | 0.70 | 0 | more (11 → 24 on LED photos) | 0.41 s |
| Halves + second look, ask when unsure (floor 0.25) | 38 | 0.73 | 0.25 | 24 | 0.41 s |
| Halves + second look, ask when unsure (floor 0.05) | 38 | 0.77 | 0.62 | 24 | 0.41 s |

Reading: the "ask when unsure" second look already reaches the target without slowing the photo. Cutting the photo in halves makes LEDs bigger and finds more of them automatically, but it costs 0.41 s and more wrong LEDs. All of these numbers come from 2 people's drawings, so they could easily be off by ±10 points.

## 3. What both chatbots and the research agree on

Both ChatGPT and DeepSeek ranked these near the top, independently:

1. **Train on more real LEDs from more people.** The 244 unused LEDs are the cheapest big gain (+32% LEDs, +5 people).
2. **Merge LED and diode into one detector class**, then let our crop classifier say LED or diode. The classifier already reads 56 of 60 LEDs right when the box is right. This removes the "LED called diode" and "score too low because LED and diode compete" failures.
3. **Show LED photos more often in training** (repeat LED images 2×), and optionally light class weighting (`cls_pw` 0.25).
4. **Higher input size (1280)** instead of tiling. One bigger pass is usually better than several tiles for the same cost (ChatGPT cites a Nov 2026 preprint; not checked by me).
5. **Measure better:** confidence intervals, paired comparisons, and more than 2 people in val.

Both said **do not**: more threshold tuning, more fake circles, tiling as the first fix, a big model before measuring CPU time.

## 4. The plan

### Step 1, now, no retraining (code work, about 1 day)
Ship the second look as "ask when unsure" (STATUS step B1b). It reaches 0.78 found-or-asked on val with no extra wrong LEDs. Keep tiling switched off by default (time budget), but keep it as an option to test on real photos.

### Step 2: fix the measuring (needs your OK, about 1 hour)
Make a new drafter split so that val has LEDs from about 4 people instead of 2, and train gets the rest of the people, including the 244 test-split LEDs. This changes `D-DET` (the detector's held-out set) in the preregistration. That file is still a DRAFT, so this is allowed, but it needs an ADR. The real student-photo test set (D1) remains the final, independent check.

### Step 3: one retrain on Kaggle (needs your OK and one click, about 3.5 h)
All data changes together, at the same 1024 px input:
- the new split (more LEDs, more people)
- LED and diode merged into one class (`led_or_diode`), the crop classifier decides
- LED images repeated 2× in the train list
- `cls_pw` 0.25

We change several things in one run on purpose, because each run costs about 3.5 h. The comparison is new run vs old model on the same new val split.

### Step 4, only if Step 3 is not enough: a second retrain at 1280 px
Measure CPU time first. A rough guess is about 230 ms (now 148 ms), budget 500 ms.

### Not doing
- more fake circles (made it worse)
- `other` boxes through the classifier (0 recovered)
- downloading CGHD v16 (only about one more person, 4.9 GB)
- YOLO26s or a P2 head before Steps 3–4

## 5. What still cannot be fixed this way
LEDs that the detector never sees at all (circled ones, about 4 with no box). Only real drawings like students make (step D1) can show how common these really are.
