# 05 — Perception Pipeline (photo → netlist)

Perception is the highest-risk part of this project (see [16-risks-ethics-privacy.md](16-risks-ethics-privacy.md)). Every stage outputs a confidence, and every stage has a golden-fixture test.

## 1. Preprocessing (`perception/preprocess.py`)
1. **Decode and normalize:** apply EXIF orientation, then strip EXIF. Convert to RGB and resize so the longest side is 1600 px.
2. **Page detection:** convert to grayscale → Gaussian blur → Canny → largest 4-point contour (`cv2.approxPolyDP`). If found, perspective-warp to an upright page. If not found, use the full frame and set `page_found=False` (this is not fatal).
3. **Illumination correction:** divide by a large-kernel morphological closing (background estimate), then apply CLAHE.
4. **Binarization:** adaptive Gaussian or Sauvola threshold (scikit-image `threshold_sauvola`, window about 25–35 px; tune on dev). Produces `ink_mask`.
5. **Ruled/grid line suppression (optional, NOT implemented; B2, 2026-12-10, `docs/research/b2-grid-paper.md`):** the stroke-width and pen-level variants help on synthetic drawings but delete thin wires on real photos, so none is switched on. detect long, thin, regularly spaced lines with morphological opening using long horizontal and vertical kernels. Remove them only when they are **periodic** (hand-drawn wires are not), checked with an FFT peak or spacing regularity.
6. **Quality metrics:** variance of the Laplacian (blur), mean brightness, ink ratio. Thresholds live in `config/thresholds.yaml`.

**Output:** `warped.png`, `ink_mask.png`, `quality{}`.

## 2. Component detection (`perception/detect.py`)

### 2.1 Class mapping from CGHD (59 classes) to the v1 set
Exact CGHD class names must be read from the dataset's class list on Day 1. Build `training/class_map.yaml` like this:
| v1 class | Map from CGHD classes (examples; verify names) |
|---|---|
| resistor | resistor, resistor.adjustable (→ resistor) |
| dc_source | voltage.dc, voltage.battery (or keep `battery` separate) |
| led | diode.light_emitting |
| diode | diode, diode.zener (→ diode, flag zener) |
| switch | switch (open/closed decided by the VLM crop) |
| lamp | lamp |
| capacitor | capacitor.unpolarized, capacitor.polarized (keep a polarized flag) |
| ground | gnd |
| junction | junction |
| crossover | crossover (if present; it's key for wire tracing) |
| text | text (used to locate value labels) |
| *(ignored)* | everything else → drop from training labels, or keep as an `other` class so the detector learns *not* to confuse them |

Keeping an `other` class is recommended: it lets the system say "unsupported component" instead of mislabelling it.

### 2.2 Training (CPU, zero GPU)
- Model: `yolo26n` pretrained weights → fine-tune at `imgsz=640` (try 800 if small symbols get missed), `epochs≈60–100` with early stopping, `batch` sized to RAM, `device=cpu`, `workers=4`.
- **Expect hours, not minutes, on CPU.** Run overnight. Check the time per epoch on Day 2 and shrink the dataset or image size if needed. Do not plan on a GPU.
- Split CGHD **by drafter/person** if that metadata exists (avoids leakage from one person's drawing style). Otherwise split by image.
- Augmentations: rotation ±10°, perspective, brightness/contrast, blur, JPEG artefacts, and **90° rotations with matching label changes** (schematics appear in all orientations).
- Export: `model.export(format="onnx", dynamic=False, simplify=True)`. Inference runs through `onnxruntime` CPUExecutionProvider. Record the weights SHA-256 into `versions`.

> **Implementation note (Colab path, ADR-0010):** training may run on a free Colab T4; inference stays CPU/ONNX. Scripts: `training/convert_cghd.py` (CGHD Pascal VOC → YOLO through `training/class_map.yaml`; unmapped CGHD classes become `other` and are listed in `unmapped_classes.txt` so the map is fixed by hand, never guessed; split by drafter when every file names one and there are ≥3 drafters, otherwise by image, seeded from `config/seeds.yaml`; writes `data/cghd_yolo/`, `training/data.yaml` and `data/cghd_yolo.zip` with its SHA-256), `training/train.py` (`--device cpu|cuda`, imgsz 640, 80 epochs with patience 20, seed + `deterministic`, ±10° rotation, perspective 0.0005, no flips because polarity is not mirror-invariant, Albumentations 90° rotations/blur/brightness-contrast/JPEG; checkpoints every 5 epochs; prints mAP@0.5, mAP@0.5:0.95, per-class AP/recall and the Gate G1 verdict), `training/export_onnx.py` (default head = classic layout; prints the SHA-256; saves Ultralytics predictions on 20 val images) and `training/verify_onnx.py` (runs the file through `Detector` on CPU, checks layout, class order and box parity with those predictions). `training/colab_train.ipynb` drives the same scripts on Colab with pinned versions from the `uv.lock` `train` group. `training/kaggle_train.ipynb` is the same pipeline for a Kaggle GPU (about 30 free GPU hours a week; Settings > Accelerator GPU and Internet On): the training code is embedded in the notebook, CGHD comes from Zenodo, and outputs go to `/kaggle/working/runs/` (kept by Save Version). It trains from scratch because a Colab checkpoint stores Colab paths. It is generated, not hand-edited; regenerate it when `training/` changes.
>
> **Current model (1024 px retrain, 2026-12-08):** `models/yolo26n_circuits.onnx` (git-ignored, 10.13 MB, SHA-256 `0e5f260ae0786c2c028ec88aa73b9207a15e43fb49067ed04f66e5315ed237b8`), trained at 1024 px on CGHD with the real-image-size fix and ADR-0011 labels; classic head, output `[1, 18, 21504]`, 1024 px input (read from the model by `detect.py`); CPU latency p50 148 ms / p95 155 ms on the dev laptop; `verify_onnx.py` passes (358/358 reference boxes). Val (480 images, 60 in-scope LEDs): mAP@0.5 0.680, mAP@0.5:0.95 0.425, mAP@0.5 excluding `other` 0.676 (G1 needs 0.60: met), diode recall 0.803 (met), LED recall 0.567 (needs 0.75: **not met**), so **Gate G1 still fails on LED recall only**. Earlier models are kept git-ignored: `yolo26n_circuits_prev.onnx` (640 px retrain, `a03266d7…7ddd`, mAP@0.5 0.522) and `yolo26n_circuits_v1.onnx` (first model, `b12d00fe…7851`, mAP@0.5 0.505).

> **Circled LED/diode copies (ADR-0012, tried 2026-12-09, not adopted):** `convert_cghd.py` can add synthetic train-only copies with LED/diode boxes inside a hand-drawn circle (`circled_copies` in `training/class_map.yaml`, switched off). The trial model (`0fca6c6e…`, kept git-ignored as `yolo26n_circuits_circ.onnx`) had LED precision 0.308 against 0.525 at the same threshold, so the active model is still the 1024 px model above.

> **Per-class thresholds (2026-12-08, model `0e5f260a`):** tuned on val (dev). `led: 0.45` cuts false LEDs 29 → 15 (precision 0.525 → 0.681) with recall unchanged at 0.533 (32/60, measured after the LED/diode merge), in both LED drafters. Diode stays at the default 0.35 (F1 flat 0.825–0.832 over 0.20–0.40). No threshold reaches G1's LED recall 0.75 (even 0.05 gives 0.683), so G1 still fails on LED. Re-tune whenever the model changes.

> **Optocoupler LEDs (ADR-0011, 2026-12-08):** `convert_cghd.py` writes a `diode.light_emitting` box as `other` when at least 80% of it lies inside an `optocoupler` or `integrated_circuit` box (rule `contained_remap` in `training/class_map.yaml`). CGHD v14: 156 boxes (train 100, val 16, test 40); val LEDs 76 → 60. The manifest counts them in `contained_remapped`. Models trained before this rule (including the current one) still saw these boxes as LEDs.

> **Decoder (2026-12-07):** `detect.py` decodes at the lowest of `default_conf` and every `per_class_conf` value, then applies each class's own threshold, so a class threshold may sit below the default (tune it on the dev split only; since 2026-12-08 `led: 0.45`, see the threshold note below). Each detection keeps its runner-up class and score (`Detection.alt`). Overlapping boxes of look-alike classes listed in `class_families` (now `[led, diode]`) are merged at `nms_iou`: the higher score wins and the loser becomes `alt`. The perceiver turns an LED/diode call whose runner-up is the other class and scores at least `led_diode_tie_ratio` (0.5) × the winner into `Ambiguity(kind="component_class", options=["led","diode"])`, so a close call goes to the confirmation step instead of being picked silently (impact `impact.led_vs_diode`). Both classes use anode/cathode roles, so the answer only changes `kind`.
> - **CPU fallback:** the same `train.py` with `--device cpu` (`uv sync --group train` first). Slow but needs nothing external.
> - **Privacy:** only the public CGHD zip and the training code go to Drive/Colab. Never student, drawer or `eval/` photos (CLAUDE.md rule 7). The notebook holds no keys or tokens; outputs are cleared before commit.
> - **Resume:** `runs/` lives on Drive. After a disconnect rerun cells 1–6, then the resume cell (`train.py --resume`, which reloads `<project>/<name>/weights/last.pt`; the resolved data.yaml is stored next to the run so the checkpoint finds it again).
> - Ultralytics/Albumentations live only in the `train` dependency group (AGPL, ADR-0002); the API never imports them.

### 2.3 Fallback chain (decided at the Week-1 gate)
1. YOLO26n reaches mAP@0.5 on the v1 classes ≥ the gate in [12-roadmap-30-days.md](12-roadmap-30-days.md) → use it.
2. Otherwise → **hybrid**: YOLO proposes boxes and a VLM classifies each crop (structured output). This costs more per sketch but needs no training.
3. Last resort → VLM detection on a tiled image, with boxes returned as JSON. This is the least reliable; it is a documented fallback that must be evaluated, not assumed.

> **G1 outcome (2026-12-09, ADR-0013):** G1 failed on LED recall only, so step 2 applies, in a narrower form: a second look only at look-alike family proposals (led/diode, capacitor_polarized/capacitor, battery/capacitor), on crops of the original photo. A local crop classifier judges first, then the VLM crop reader if it is unsure, then a question to the student. The detector stays `0e5f260a`.
>
> **Wired in (B1b, 2026-12-09):** `app/perception/second_look.py`. The detector now proposes LED/diode boxes down to score 0.05 (`second_look.proposal_floor`); a 96 px crop classifier says diode / led / none. Drop if p(none) >= 0.5; accept the classifier's label only if the detector score is >= 0.45 and the classifier's winner is above 0.65; otherwise ask "LED, diode or neither?" (answer `none` removes the symbol). The local-then-VLM step is not built: the local classifier plus a question to the student is the whole second look for now. Without `models/second_look_led_diode_none.onnx` the perceiver behaves as before.

### 2.4 Confidence calibration
Fit temperature scaling or isotonic regression of detection confidence against correctness on the dev split, so thresholds mean something. Store the parameters in `config/calibration.json`.

## 3. Axis, terminals and polarity (`perception/polarity.py`)

### 3.1 Axis and terminals (deterministic)
- For two-terminal parts: axis = the long side of the bbox, refined by a PCA of ink pixels inside the box.
- Terminals = the two points where the axis meets the bbox edges, **snapped** to the nearest ink pixel outside the symbol body (search in a small band beyond the bbox).
- Ground: a single terminal at the top of the symbol (the side with the vertical stem). Determine the stem side by ink-density asymmetry.

### 3.2 Polarity (LED, diode, battery/DC source, polarized capacitor)
Polarity is the failure mode the research flags: paper L reports source polarity hallucination, and paper K reports that neither model detected wrong polarity. So we use **three independent votes**:
1. **Geometry vote (CPU):**
   - *Diode/LED:* the triangle side vs the bar side. Project ink density along the axis: the bar is a narrow, high-density stripe perpendicular to the axis, and the cathode is on the bar side.
   - *Battery:* the longer plate is "+".
   - *Source:* look for a "+" glyph near one terminal.
   - Output: a direction and a confidence.
2. **VLM crop vote A:** send a tight crop (padded 20%), rotated so the axis is horizontal, with prompt `prompts/polarity_crop.md`. The schema is `{"cathode_side": "left|right|unsure", "confidence": 0-1}`.
3. **VLM crop vote B:** the same crop **mirrored horizontally**, with the answer mapped back. This catches position bias: if the model always says "right", A and B disagree.

**Decision rule:** polarity is accepted if at least 2 of 3 votes agree, the VLM votes are not contradictory after mirroring, and the combined confidence is ≥ `polarity_accept` (default 0.8, tune on dev). Otherwise it becomes an `Ambiguity(kind="polarity", impact=1.0)` for human confirmation.

> **Implementation note (v1):** `perception/polarity.py`. Axis = the pair of opposite bbox edges with wire ink just outside them (fallback: PCA, then the long side). Terminals snap to the nearest ink pixel in a `polarity_terminal_band_px` band beyond the edge. Diode/LED geometry vote: the perpendicular ink extent of the largest connected blob (LED arrows are separate blobs and are dropped) is fitted along the middle 60% of the body; it shrinks toward the cathode. Battery vote: the outer plate with the smaller extent is "−". VLM votes are injected as a `CropVoter`; vote B gets the horizontally mirrored crop and its answer is mapped back. Without a VLM, see ADR-0008 (geometry-only acceptance at `polarity_geometry_only_accept`). Ambiguity questions say "I couldn't tell…" (blame the ink).

> This voting design is itself an experiment. Report geometry-only, VLM-only, and the combined vote in the ablations ([11](11-evaluation-protocol.md)).

### 3.3 Values
- Find `text` boxes whose centre is within distance *d* of a component, assigning each text box to its nearest component (Hungarian assignment if contested).
- Read with a VLM using `prompts/value_crop.md` (schema `{"text": str, "confidence": float}`), then parse with `sim/values.py` ("4k7" → 4700, "9V" → 9.0, "220Ω" → 220).
- Missing or unreadable values: numeric checks that depend on them are skipped and marked `skipped_reason`; topology and polarity checks still run.

> **Implementation note (v1):** `perception/readers.py`. Labels are assigned with `scipy.optimize.linear_sum_assignment` on box-to-box gaps (a label may sit at most one component length away). `VLMReaders` sends one PNG crop per call (never the full photo) via `LLMClient.complete(..., images=[...])`; the image hash is part of the response-cache key. A reading below `value_read_accept`, an unparsable text, or a unit that clashes with the component kind ("9V" next to a resistor) becomes `Ambiguity(kind="value_unreadable", options=[])`; the student's free-text answer is parsed with `sim/values.py` in `_apply_confirmations`. Any provider error returns "unsure"/empty, never a guess. With no "fast" LLM tier configured, labels are not read and numeric checks are skipped (recorded in `perception_issues`).

### 3.4 Switch state
A VLM crop classifies open vs closed (schema-constrained, `prompts/switch_crop.md`), with a confidence. In v1 an unsure switch becomes `Ambiguity(kind="component_class", options=["switch_open","switch_closed"])` with impact `impact.switch_state`; simulating both states to compute impact is still to do. Low confidence becomes an ambiguity with `impact` depending on whether the verdict changes. Compute that by simulating both states, which is cheap.

## 4. Wire tracing (`perception/wires.py`)
1. **Mask components:** fill every component bbox (dilated by a few px, *excluding* the terminal snap points) and every text bbox with background. What remains in `ink_mask` is mostly wires.
2. **Skeletonize:** `skimage.morphology.skeletonize`, then prune spurs shorter than `spur_len` px.
3. **Build a pixel graph:** skeleton pixels become nodes, with 8-neighbour edges. Classify pixels by degree: endpoints (1), path (2), branch (3), cross (≥ 4).
4. **Contract to a segment graph:** collapse degree-2 chains into segments, each with a polyline and direction at both ends.
5. **Gap bridging:** hand-drawn wires have small breaks. For each pair of endpoints within `gap_px`, bridge if the directions are compatible (angle < 30°, or a perpendicular approach to a segment for T-junctions). Use a KD-tree. Each bridge records a confidence that decays with distance.
6. **Junction vs crossover:**
   - Degree-3 node (T) → **connected**.
   - Degree-4+ node (X) → **connected only if** a `junction` dot was detected there (or the ink blob at the node is filled, measured by an area-ratio test). Otherwise → **crossover**: split it into two pass-through paths by pairing the incident segments with the straightest continuation.
   - If the dot evidence is weak (between thresholds) → `Ambiguity(kind="junction_vs_crossover")`.
7. **Terminal attachment:** a terminal attaches to the wire segment whose endpoint (or nearest skeleton pixel) is within `attach_px`. Terminals with nothing attached → `dangling` (could be an intentional open circuit or a perception miss) → `Ambiguity(kind="dangling_wire", impact=0.3)`.

**Output:** a list of wire groups, where each group is the set of terminal IDs electrically joined, plus the ambiguities.

> **Implementation note (v1):** the "filled blob" test uses two measures at an X node, both in `config/thresholds.yaml → wires`: `blob_ratio` (thickest ink near the node, from a distance transform, divided by the median stroke width; a plain crossing scores ~1.4, a drawn dot ~3) is the primary dot signal (`junction_blob_ratio`), and the disk `fill_ratio` (`junction_fill_hi`/`junction_fill_lo`) decides between crossover, ambiguous and connected. Stroke width = 2 × median distance-transform value on the skeleton. Every X node's measures are logged in `WireResult.debug["junctions"]` so the thresholds can be tuned on the dev split. Synthetic hard cases live in `tests/golden/test_wires.py`.

> **Implementation note (v1, perceiver):** `app/graph/perceiver.py::PipelinePerceiver` chains the stages: detections → components with reading-order IDs (`R1`, `D1`, `V1`, `S1`, `GND1`; `training/class_map.yaml` lists the classes) → `text` boxes masked out of the ink → `polarity.assign_terminals` → switch state (an injected reader, else a `component_class` question "I couldn't tell if switch S1 is drawn open or closed") → `wires.trace_wires`. An `other` detection raises PerceptionError ("a symbol I don't support yet"), so the graph abstains. When the student answers a `dangling_wire` question with `perception_miss`, `validate_netlist` abstains and asks for a retake. Detector, VLM crop voter and switch reader are constructor arguments, so tests and the eval harness can inject fakes.

## 5. Netlist construction (`perception/netlist.py`)
- **Union-find** over terminal IDs: union all terminals in the same wire group, and union across closed switches (an open switch = no union; or model it as a large resistance in sim).
- **Ground:**
  - If a ground symbol exists → its net is `N0`.
  - Else → choose the negative terminal of the (single) source as the reference and add `info` violation `C02_NO_GROUND_SYMBOL`. This is a teaching note, not an error, at A-Level.
- **Net naming:** `N0` for ground, then `N1..Nk` by left-to-right, top-to-bottom order of their first terminal (stable for the UI).
- **Validation:**
  - Every two-terminal component has 2 distinct terminal nets (if both terminals are on the same net, that's a "shorted component" → a check, not a perception error).
  - No terminal belongs to two nets.
  - Report unattached terminals.
- **Serialization:** `Netlist.to_json()` for the UI and MCP; `Netlist.to_spice()` in [06](06-simulation-and-checks.md).

## 6. Clean schematic redraw (for the UI)
v1 doesn't need auto-layout. Render clean SVG symbols at the **detected component positions and axes**, and draw wires as orthogonal polylines that follow the traced skeleton (Douglas–Peucker simplified, then snapped to horizontal and vertical). This keeps the student's layout recognisable, which matters for "this is *your* circuit".

## 7. Perception tests (`tests/golden/perception/`)
- 20 fixture images with hand-labelled `expected_netlist.json`.
- Metrics per fixture:
  - component precision/recall by class
  - polarity accuracy
  - **netlist exact match** (graph isomorphism with component labels, via `networkx.is_isomorphic` with node/edge match functions)
  - net-level F1 (pairs of terminals correctly same-net or different-net)
- CI fails if the golden-set exact-match drops by more than 1 fixture compared with `main`.

> **Wire tracer update (B4a/B4b, 2026-12-10):** detected `crossover` boxes are now passed to `trace_wires`. The ink inside is erased and the four stubs that end at the box are paired straight through; a junction dot or filled blob inside the box adds a `junction_vs_crossover` question instead of a silent choice. Gap bridges that would run through a component box are rejected. Thresholds: `wires.crossover_pad_px`, `wires.crossover_stub_tol_px`.

> **Learned polarity (B3, 2026-12-10, ADR-0015):** `app/perception/learned_polarity.py` adds a third polarity voter (CNN on the axis-normalised crop; LED, diode, battery, polarized capacitor). It decides alone at confidence >= `polarity_learned_accept` (0.9); a disagreement with an accepted vote becomes a question. Optional: needs `models/polarity_cnn.onnx`.
