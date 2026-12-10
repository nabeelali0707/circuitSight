# B2: ruled and grid paper (2026-12-10)

**Question.** Printed ruling or grid lines can be read as wire ink and join nets that should be separate. Does it happen, and does a filter fix it without hurting normal photos? (Gap G2 in `wires-vs-related-work.md`.)

## What could and could not be measured
CGHD has boxes but no netlists, so exact-match cannot be scored on real grid-paper photos. Two measures instead:
1. **Synthetic, exact answers** (`training/grid_eval/grid_paper_eval.py`): five drawings with known nets (loop, loop with a gap, X crossing with and without a dot, T junction) rendered as pen on paper (illumination gradient, noise 1.5, blur) with none / ruled / grid printed lines, three spacings (22, 30, 42 px), three line grays (150, 185, 210), thin or thick lines, plus pencil-weight pen. Each goes through the app's own illumination correction and binarisation, an optional filter, then `trace_wires`. A match means the nets with two or more terminals equal the clean drawing's. One seed, so 180 grid cases and 20 plain cases per filter; raw rows in `b2-grid-synthetic.json`.
2. **Real photos, ink kept**: the filter run on 84 CGHD val photos (the 24 with the strongest periodic-line score plus 60 others), looking at how much ink survives and at crops before and after.

(First attempts were invalid and are not reported: noise 3.0 broke even plain paper, and an earlier metric counted a dangling terminal as a net.)

## Results, synthetic (exact net match)

| Filter | Plain paper (20 cases) | Ruled (90) | Grid (90) |
|---|---|---|---|
| none (current) | 20 | 84 | 57 |
| stroke width (distance-transform core, dilated back) | 20 | 89 | 65 |
| periodic-line removal with notch healing | 12 | 45 | 39 |
| pen-level gray threshold | 20 | 84 | 66 |

So printed lines do hurt: dense or thick grid costs about a third of matches (grid 63%, ruled 93%). By scene, loops fail more than crossings; by line style, thick lines at mid contrast (gray 185, 2 px) are worst (12 of 30).

## Results, real photos
* Pen-level threshold: median ink kept 0.51 on grid-like photos and 0.70 on others; on several photos almost all wires disappear.
* Stroke-width filter: median 0.52 and 0.72; thin wires (real pens are 2 to 3 px wide at 1600 px, my synthetic ones 6 px) are deleted along with the ruling. 65 of 84 photos lose more than 20% of their ink.
* The periodic-line remover was already worse than doing nothing on synthetic plain paper (12 of 20), so it was not run on real photos.

## Decision
**No paper-line filter is switched on.** The two that help on synthetic drawings do so because my synthetic pen is thick and dark; on real photos both would delete wires, which is worse than the grid problem. The existing illumination correction plus Sauvola already removes most faint printed lines in the real crops viewed (what remains is dashed vertical remnants).

## Open
* The cost of grid paper on real photos is unmeasured until B5/B6 give reference netlists; check it there on the subset drawn on grid paper.
* A filter would need to be scale-aware (estimate the pen width from the image) and tested on real photos before use; a periodic-line detector also needs a gate that does not fire on drawn symbols. Not worth building before B6 shows the size of the problem.
* The fallback is the one already in the roadmap: a "draw on the CircuitSight sheet" input mode (docs/12).
