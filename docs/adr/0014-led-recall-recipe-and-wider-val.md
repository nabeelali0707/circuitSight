# ADR-0014: LED recall recipe: wider val split, LED images repeated, light class weighting

**Status:** Accepted (2026-12-09). Follows ADR-0013 (the second look) and `docs/research/led-recall-plan.md`.

**Context:**
- All 60 val LEDs came from 2 drafters (d21 16, d22 44), so "LED recall" measured two handwriting styles.
- Train had 752 LEDs from 19 drafters; the CGHD test split holds 244 LEDs from 5 other drafters and has never been used for training or tuning.
- Two independent expert answers (ChatGPT, DeepSeek) and the docs ranked the same cheap levers first: more LED exposure, class weighting, a better LED measurement.

**Decision:**
1. **Wider val split.** `split_drafters` in `training/class_map.yaml` (version 4) moves drafters 9 (56 LEDs) and 24 (48 LEDs) from train to val. Val becomes 672 images with **164 LEDs from 4 drafters**. Train becomes 2,021 images with 648 LEDs.
2. **The CGHD test split is unchanged and stays out of training.** It is the only independent LED check we have (244 LEDs, 5 drafters) until real student photos exist (step D1). It is read once at the end, to compare the old and new model, and never used to choose a setting. This departs from the earlier idea in the research note to train on those 244 LEDs; if the recipe works, a final production model can be trained on train plus val later with no further tuning.
3. **LED images are repeated.** `oversample: {classes: [led], extra_copies: 1}` writes one extra copy of every train image that has an LED (395 images). Train only. Mosaic and the other augmentations still vary the copies.
4. **Light class weighting.** `--cls-pw 0.25` (Ultralytics `cls_pw`: weight proportional to (1 / class count) to the power 0.25, normalised). Classes with few boxes (LED, DC source, lamp, battery) count more in the classification loss.
5. **Not done in this run:** merging LED and diode into one detector class. Our decoder already keeps one box per LED/diode symbol and records the runner-up, so most of the benefit exists, while a merged class touches the thresholds, class map, perceiver and tests. Reconsider if this run is not enough. Resolution (1280 px) and tiling are also left for a possible later run.
6. Everything else stays equal to the 1024 px run (80 epochs, patience 20, batch 8, seed 1234, ADR-0011 labels).

**Consequences:**
- The new model cannot be compared with the old one on the new val: the old model trained on drafters 9 and 24. Fair comparisons: (a) both models on the unchanged old val drafters (d5, d12, d21, d22, d29: 60 LEDs) and (b) both models on the untouched test split, once at the end.
- Val is 40% bigger (672 vs 480 images), so the numbers cost more time to compute.
- D-DET in the draft preregistration should say "the CGHD held-out drafters in `class_map.yaml`" when it is filled in (step D2). It is still a DRAFT, so no frozen item changes.
- If the new run does not beat the old one on the shared checks, the active model stays `0e5f260a`.

**Alternatives considered:**
- Train on the 244 test LEDs: more data, but nothing independent left to measure.
- Keep the old val: simple, but every LED decision would still rest on 2 people.
- Merge LED and diode now: larger code change than the expected gain justifies before the cheap levers are tried.
