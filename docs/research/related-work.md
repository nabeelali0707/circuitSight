# Related work: what we read and what we took (STATUS step A4, 2026-12-09)

Four open-source projects and one paper, read through a page-summarising tool. Where the source text was not read, the item is marked "less sure". No code was copied.

| Project | Licence | What it is | What we take | What we skip |
|---|---|---|---|---|
| [circuit-reader](https://github.com/Fogued/circuit-reader) (Fogued) | AGPL-3.0 (ideas only) | YOLO11m on Digitize-HCD scans plus a TrOCR value reader; test mAP@0.5 0.989 | The warning that scores on clean scans, split by image, do not carry over to phone photos (it suggests a lower threshold, 0.25, for photos) | TrOCR (1.3 GB, weights not released); its split leaks the same circuit across train and test |
| [CircuitVision](https://github.com/JKc66/CircuitVision) (JKc66) | Apache-2.0 per its About panel (LICENSE file not read) | YOLO plus fine-tuned SAM 2.1 wire masks plus Gemini for values and directions | Numbered overlay on the image for VLM value reading (low priority); a VLM giving direction plus the reason (sign or arrow) | SAM 2 wires (15–20 s per image on CPU, accuracy figure undefined); no confidence passed from the VLM |
| [MLEE-LTSPICE](https://github.com/rahulbhatyogesh/MLEE-LTSPICE) (rahulbhatyogesh) | none found | YOLOv8s on CGHD plus skeleton wires plus LTspice export; split by drafter | Crossover stubs paired only if roughly opposite; gap repair must not cross a symbol box; flat-field plus stroke-thickness filter for ruled paper; a small diode-polarity network trained on CGHD rotation labels that abstains; merge-until-port-count repair. Honest reporting: exact-match netlists 0.33 | Component values are not read; no LED class (less sure: from its class-merge code) |
| [circuitrecognition](https://github.com/mputak/circuitrecognition) (mputak) | none found | YOLOv5-m on CGHD plus junction-pair wires to LTspice | Nothing | No metrics, no licence, no crossover handling |
| Wang et al., Sensors 26(11) 3440 (2026) | code "for research"; weights on Hugging Face (licence unknown); benchmark not public | 1,317 phone photos; YOLOv10 plus HAWP line keypoints plus rule-based graph; end-to-end 95.14% | Learned polarity predictor beats rules (99.4% vs 81.8%, §3.3); crossover pairing matters (ablation §3.6: connectivity wrong on 947/1,317 without it); evaluation habits: two annotators (98.25% agreement), terminal-pair ground truth, Wilson intervals, results by difficulty, failure taxonomy | HAWP keypoints and DBSCAN (needs a GPU-class budget); DINOv2 subtype refinement (licence not checked) |

## Findings for us
1. **Nobody reports LED vs diode numbers.** There is no recipe to copy for our main weakness.
2. **Our detector is level with the best recent paper:** mAP@0.5 0.68 on our drafter-held-out split against 0.707 on public CGHD (the splits differ, so only "same ballpark").
3. **Our abstain-and-ask design goes further than all of them.**
4. Ideas adopted are tracked as STATUS steps B2 (ruled paper), B3 (learned polarity), B4a–c (wires), B5 and D3 (evaluation). The second-look classifier was built and measured (`second-look-results.md`).

## Licence rule
Copyleft (AGPL) and unlicensed code is read for ideas only. Nothing in this repo was copied from these projects.
