# B5: reference netlists for real photos (2026-12-10), first part

**Goal.** Gate G2 (netlist exact-match on real photos) and the real-photo cost of grid paper (B2) need photos with known nets. CGHD has boxes and rotation but no connectivity, and the D-CS photos (`eval/datasets/dcs/`, generator netlists) do not exist yet because nobody has drawn them (D1, needs you). So this is a stand-in dev set built from CGHD photos.

## What was built
* `eval/datasets/devset.py`: picks small pure-DC photos, draws numbered boxes on them (`overlay`) so nets can be read off, expands drawing-level specs to per-photo files (`build`), checks every file (`validate`), and turns nets into terminal-pair labels (`pairs`).
* `eval/datasets/dev_drawings.yaml`: the draft nets, one entry per hand drawing.
* `eval/datasets/dev/<photo>.json`: 40 photos, 11 drawings, 9 circuits. Photos stay in `data/raw/` and are not committed; files hold the CGHD key and the nets.
* Tests: `tests/eval/test_devset.py` (11).

## What is in it
| | Photos | Drawings | Meaning |
|---|---|---|---|
| tier `dev` | 16 | 4 | Drafters 12, never used for training or tuning (the val drafters). Clean for every stage. |
| tier `tracer` | 24 | 7 | Drafters the detector and polarity model trained on. Use for wire tracing and netlist logic only, never for a detector or polarity result. |
| paper | 28 plain, 8 ruled, 4 grid | | The ruled and grid photos let B6 measure what B2 could only simulate. |

Circuits: series loops (source, switch, resistor, capacitor, diode), three resistors in parallel, two in series, a source feeding R1 then a capacitor and a resistor-LED branch (one on grid paper), and a resistor plus capacitor feeding two parallel resistors. The five test drafters of D-DET are never used.

## Limits, stated plainly
* **Small and easy.** The dev-drafter DC subset is only 2 distinct circuits (6 drawings): CGHD is mostly electronics with transistors and ICs, which v1 does not cover. The tracer tier adds 7 more circuits. All are 3 to 6 components, no crossings or junction dots beyond simple T nodes. G2 on this set says little about harder drawings; D-CS photos from real drawers are still needed (D1).
* **Labels are a draft by one AI annotator.** I read each drawing from a numbered overlay. The only independent check so far: the dataset's own rotation labels for the three diodes/LEDs agree with my readings (D1 points right, the LED in C9 points down, the LED in C16 points left). A human second annotator on a sample is still to do (step B5b); until then every file says `"status": "draft"`.
* **Excluded:** d24_C277 (two-way staircase switches have three terminals, not in the v1 model), d-1_C-17 (several external terminals), and drawings with out-of-scope symbols.
* **One drawing skipped** (d10_C109_D2): I had only checked D1's orientation.
* **Id matching.** All photos of a drawing share the nets read from P1; ids are mapped by position, and 4 photos where the mapping was not clearly unique were left out (d10_C109_D1 P2 and P4, d10_C113_D1 P2 and P4). Source polarity (battery or DC source +/-) is taken from the "+" marks I could read, with no dataset label to check it against.
* Terminal "a" of a resistor is the end nearer the "+" side or first in reading order; scoring must treat a and b as interchangeable for symmetric parts.

## Next
B5b: a human reviews a sample (and the drawings I marked unsure) and records agreement; B6 scores the pipeline against these files (nets and terminal pairs), by tier and by paper type.
