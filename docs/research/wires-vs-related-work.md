# Wire tracer compared with related work (STATUS step A3, 2026-12-09)

Compares `apps/api/app/perception/wires.py` (and `preprocess.py`) with the wire-handling ideas in:
- MLEE-LTSPICE `wires.py`: read through a summarising fetch tool, no licence found, so ideas only.
- Wang et al., "Vision-Based Topology-Consistent Structural Parsing of Hand-Drawn Circuit Diagrams", Sensors 26(11) 3440, 2026, §2.4.5 and §3.6.

Nothing was built in this step. The results feed steps B2 and B4 in STATUS.md.

## What we already have

| Idea | Ours | Theirs |
|---|---|---|
| Erase symbol boxes, then skeletonize | yes (`mask_components`, pad 4 px; junction boxes kept) | MLEE: same, junction boxes kept |
| Junction dot = connected | yes: detected dot within 12 px, or an ink blob ≥ 2.2× stroke width, or fill ≥ 0.60 | both papers: same idea |
| Plain X crossing = not connected | yes: 4-way node with fill ≤ 0.40 → straight-through pairing; between 0.40 and 0.60 → ask the student | Wang: straight-through pairing |
| Gap repair with a direction test | yes: endpoint to any wire pixel within 18 px inside a 30° cone | MLEE: endpoint to endpoint within 24 px facing each other (about 44°), or up to 4× further if almost collinear (about 18°) |
| Unsure → ask | yes: dangling-wire and junction-vs-crossover questions | MLEE abstains only on diode polarity and transistor pins; Wang does not abstain |

## Gaps, most important first

### G1. Detected crossover boxes are thrown away (high)
- `perceiver.py` puts `crossover` in `NON_COMPONENT`, so the detector's crossover boxes never reach the wire tracer. The detector does learn them: 6,166 train boxes, AP@0.5 0.659.
- **Plain X crossings** are mostly fine anyway: the fill test pairs them straight through.
- **Hump (bridge) crossovers are not fine.** One wire hops over the other with a small arc. The skeleton gives two 3-way (T) nodes, and the tracer always treats T nodes as connected, so **the two nets get shorted together**.
  - A contact sheet of 24 CGHD crossovers from 22 drafters showed 3 humps (about 1 in 8) and 21 plain X crossings. Many crops were on grid paper.
- Evidence it matters: in Wang et al.'s ablation, removing crossover pairing breaks connectivity on 947 of 1,317 images. MLEE erases the crossover box and pairs the stubs that leave it in roughly opposite directions (within 45°), leaving the two wires unconnected.
- **Proposed fix:**
  1. Pass crossover boxes to `trace_wires`.
  2. Erase each crossover box, as MLEE does.
  3. Pair the wire stubs leaving the box straight through, but only if they pair cleanly.
  4. If a junction dot or a filled blob sits in the same box, or the stubs don't pair cleanly, ask the junction-vs-crossover question.
- **Golden tests:**
  - hump crossover → two nets
  - plain X crossover with a box → two nets
  - X crossing with a dot and a crossover box → ask

### G2. Ruled and grid paper is not filtered (high, to be measured)
- `preprocess.py` does background division plus CLAHE, then a Sauvola threshold and a 2×2 opening. Nothing removes thin printed lines.
- Grid paper is common in CGHD (several of the 24 crops above), and students draw on lined or grid paper. If a grid line survives the threshold, it becomes "wire" and joins nets that should be separate.
- MLEE's stroke-width filter:
  - Use a distance transform and keep ink whose half-width is above a per-image percentile, with a floor of 1.2 px.
  - Then dilate back.
  - Fall back to the unfiltered mask if more than 85% of the ink would be removed.
- MLEE's own small test: exact-match netlists 0.250 (CLAHE + adaptive threshold), then 0.281 (flat-field + Otsu), then 0.333 (plus the thickness filter). Treat these as a hint only.
- **Measured in B2 (2026-12-10, `b2-grid-paper.md`): grid paper costs about a third of synthetic matches, but the stroke-width filter deletes thin wires on real photos, so it is not switched on.** Original plan:  Test the filter on CGHD val photos on lined or grid paper, measuring how often a wire touches a grid line and how often the netlist matches, before switching it on.

### G3. Gap bridges may jump across a component (medium)
- A bridge is accepted on distance and angle alone. Nothing checks whether the straight line between the two points passes through an erased component box. If it does, the bridge shorts that component out.
- MLEE forbids joins that cross an erased symbol box.
- **Proposed fix:** reject any bridge whose segment crosses a non-junction component box. This is a small change with one golden test.

### G4. Wires near a component attach by terminal point only (medium, to be measured)
- Each terminal attaches to the single nearest wire pixel within 14 px, and the terminal point comes from geometry.
- A second wire touching the same side of the box (for example, two wires drawn into one terminal) that isn't the nearest one doesn't attach, and its net may lose that part silently.
- MLEE instead collects every place a wire touches the erased box border and merges these contacts until their count equals the part's number of terminals.
- **Proposed fix:** attach every wire end that touches a component's padded box to that component's nearest terminal. Measure it on dev netlists (B6) before deciding.

### G5. Fixed pixel thresholds (low)
- `gap_px`, `attach_px`, `spur_len_px` and `junction_dot_dist_px` are fixed numbers of pixels. MLEE scales its bridge radius with image size.
- **Proposed fix:** if dev photos vary a lot in resolution, scale these with the measured stroke width. Check this during B6, not now.

### G6. Long collinear gaps (low)
- MLEE allows a gap up to 4× longer when the two ends are almost exactly in line. We don't. That helps faint pen strokes, but it also risks false joins. Revisit only if B6 shows broken straight wires.

## Not adopting
- **Wang et al.'s keypoint detector (HAWP), DBSCAN snapping and sparse graph selection:** needs a trained line detector and a GPU-class budget (2.93 s per image on an RTX 4090D).
- **CircuitVision's SAM 2 wire masks:** 15–20 s per image on CPU, and the accuracy figure has no definition.

## Order of work
1. G3 (small, safe) and G1 (high impact): golden tests first. These become STATUS step B4.
2. G2: STATUS step B2, measured before it's switched on.
3. G4, G5, G6: decide after the first dev netlist measurement (B6).
