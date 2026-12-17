# CircuitSight: live status and roadmap

**Last updated:** 2026-12-18 · **Target:** deployed within 4 days, by 2026-12-16 · **Tests:** 408 passing (plus 135 with ngspice in the container), plus 2 end-to-end on real photos; web 20 · **Active detector:** `models/yolo26n_circuits.onnx` (1024 px, SHA `0e5f260a…`, LED threshold 0.45)

Claude updates this file after every piece of work. Tick boxes: `[x]` done, `[~]` in progress, `[ ]` not started, `[!]` blocked (the blocker is written next to it). The detailed story is in [docs/devlog.md](docs/devlog.md), the original plan in [docs/12-roadmap-30-days.md](docs/12-roadmap-30-days.md).

---

## 1. Right now

- **Doing:** nothing running. Everything that needs no key, account or photo from you is done up to deploy.
- **Next up:** deploy, following [docs/deploy.md](docs/deploy.md). Accuracy tuning (grid paper, LED) stays paused until after deploy.
- **Waiting on you:** 5 to 10 phone photos of hand-drawn circuits, Fly and Vercel sign-in, the OK to push, B5b (not blocking deploy).

### Deploy list (target 2026-12-16)
- [x] 1. Whole app running locally: photo to feedback (API on 40 photos; web screen with the real API on two circuits, including claims, tutor and what-if, 2026-12-12; with real Gemini on one drawn circuit, 2026-12-13)
- [x] 2. Fix what breaks in point 1 (see update log)
- [x] 3. Real LLM for verbalizer, tutor and value reading (Gemini, `gemini-3.5-flash-lite`; Claude not tried)
- [ ] 4. Test on your phone photos, fix large problems (needs your photos)
- [x] 5. API container with ngspice inside (built and tested locally, 546 MB image, 424 MB memory in use)
- [x] 6. Privacy and safety check (no keys in code, logs or git history; EXIF stripped; 30-day deletion; delete button; rate limits; mains-voltage reply)
- [ ] 7. Host API and web (needs your sign-in)
- [ ] 8. Final phone test on the live link

Not before deploy: model training, more accuracy tuning, student pilot, demo video, thesis, frozen test evaluation (still needed for the report).

---

## 2. Gates

| Gate | Needs | State | Detail |
|---|---|---|---|
| **G1** detector (day 7) | mAP@0.5 excl. `other` ≥ 0.60; LED and diode recall ≥ 0.75 | **FAIL on LED only → hybrid path taken (ADR-0013)** | mAP 0.676 ✔, diode recall 0.776 ✔, LED recall 0.55 ✘. New dev target for the hybrid system: in-scope LEDs correct-or-asked ≥ 0.75. |
| **G2** netlist (day 14) | netlist exact-match ≥ 50% on clean dev sketches | point estimate met: 57.5% (CI 42 to 71) on 40 draft-labelled photos | not an established pass: draft labels, easy set, CI reaches 42% (B6); confirm on D-CS photos (D1) |
| **G3** product (day 21) | real phone photo to result within the latency budget, no manual steps | not started | frontend only checked against a stub API |
| **G4** feature freeze (day 26) | freeze features | not started | |

---

## 3. Roadmap

### Done so far (days 1–4)
- [x] Simulation core: values, MNA solver, ngspice deck writer, checks C01–C10 and K01–K03
- [x] Truth-contract validator (verbalizer rejects invented mistakes and numbers)
- [x] Netlist builder, preprocessing and quality gate
- [x] Analysis graph with human-in-the-loop questions, MCP servers, FastAPI routes
- [x] Wire tracing (`wires.py`): skeleton, gap bridging, junction and crossover tests
- [x] Polarity votes (`polarity.py`) and geometry-only mode (ADR-0008)
- [x] VLM crop readers (polarity, values, switches), Socratic tutor, redraw diff
- [x] Web frontend (capture, live analysis, confirmation sheet, feedback, tutor, what-if)
- [x] Evaluation harness: planted-error set (119 variants), scorer, runner, split builder (preregistration still a DRAFT)
- [x] Detector training path and CGHD conversion (ADR-0010, 0011)
- [x] Detector trained three times; 1024 px chosen by measured CPU latency (148 ms p50)
- [x] Per-class thresholds tuned on dev: LED 0.45 (false LEDs 29 → 15)
- [x] Circled-LED experiment: tried, worse, switched off (ADR-0012)
- [x] Related-work comparison of four open-source projects (summary in section 7)

### Phase A: close out week 1 (days 5–7)
- [x] **A1.** G1 decision written: [ADR-0013](docs/adr/0013-g1-fallback-hybrid-second-look.md), hybrid path with a second look at look-alike symbols
- [x] **A2.** Rotation labels: present in the raw CGHD XML for most polarity parts (LED 92%, diode 89%, battery 97%, polarized cap 88%, DC source 59%) and checked by eye to track the symbol's direction; our converter drops them today. **B3 is feasible.**
- [x] **A3.** Wire tracer compared: [wires-vs-related-work.md](docs/research/wires-vs-related-work.md). Main finding: detected crossover boxes are thrown away, so **hump crossovers (about 1 in 8 CGHD crossovers) short two nets together**. Also no ruled/grid-paper filter, and gap bridges can jump across a component.
- [x] **A4.** [related-work.md](docs/research/related-work.md): sources, licences, what we took and skipped
- [x] **A5.** Week-1 numbers in the devlog (see the 2026-12-09 week-1 summary entry)

### Phase B: make it correct on real drawings (days 8–14)
- [x] **B1a.** Second look built and measured: [second-look-results.md](docs/research/second-look-results.md). A 0.42 M-parameter CPU classifier reads LED vs diode well on exact boxes (56/60 LEDs right), but on the detector's own boxes LEDs right-or-asked reach 0.57 (gate 0.45), 0.67 (gate 0.15) and 0.77 (gate 0.05) against 0.53 for the detector alone, but the false LED calls rise 16 → 41 → 59. The 0.75 target is met only at the loosest gate, with about four times the false LEDs. It cannot recover the 11–18 LEDs with no proposal. **Re-read the same day as an ask-only policy** (accept only confident calls, ask about the rest): at floor 0.05 it reaches 0.78 right-or-asked with no more auto-accepted false LEDs than the detector alone (16 vs about 15), at 0.52 questions per photo. **Adopt; wiring is the next B1 step (B1b).**
- [x] **B1b.** Second look wired in as ask-only (ADR-0013): `app/perception/second_look.py`, ONNX classifier `models/second_look_led_diode_none.onnx` (1.7 MB, matches PyTorch to 4e-7), thresholds in `config/thresholds.yaml`, a new question "LED, diode or neither?" and a `none` answer that removes the symbol. 10 new tests, full suite 338 pass, lint and types clean. On 40 real val photos it adds 6 ms per photo (detector 183 ms) and asks 0.12 questions per photo. **Not done:** a full 480-photo re-score of the wired pipeline, and a separate accept threshold for diodes (0.45 is used for both).
- [x] **B1e.** Old vs new detector on the same 480 photos (drafters neither trained on): LED recall 0.533 vs 0.550, false LEDs 15 vs 31, diode recall 0.778 vs 0.746, LEDs right-or-asked with the second look 0.717 vs 0.667. **The new model is not better; the old `0e5f260a` stays active.** Details in ADR-0014 and `docs/research/b1e-compare.json`. With the old model the wired second look gives 0.72 right-or-asked at 0.46 questions per photo on this fair group (the earlier 0.78 was measured on val photos that also set the thresholds). G1 is still not met by the detector alone; the diode accept threshold was not tuned separately.
- [x] **B1c.** New drafter split: val LEDs from about 4 people instead of 2; train gets the other people, including the 244 unused test-split LEDs. Changes D-DET in the draft preregistration, so it needs an ADR (done, ADR-0014: val now 164 LEDs from 4 drafters, train 2,021 images, test unchanged)
- [x] **B1d.** One Kaggle retrain: new split + LED images repeated 2× + `cls_pw` 0.25, at 1024 px (merging LED and diode into one class was left out on purpose, see ADR-0014) (code and notebook ready; **Version 4 finished (Version 3 failed on my count error). Kaggle's own numbers on the NEW val: mAP@0.5 0.698, excluding `other` 0.699, LED recall 0.738, diode recall 0.692, Gate G1 still FAIL (needs LED and diode 0.75). These are not comparable with the old model (0.676 / LED 0.567 / diode 0.803), which was scored on a different val set. The fair comparison is B1e and needs the new ONNX file (10.13 MB, sha256 `d2a96f50…`), not downloaded yet**; not done until results are read)
- [x] **B2.** Ruled/grid-paper test done; **no filter adopted** ([b2-grid-paper.md](docs/research/b2-grid-paper.md)). Synthetic drawings with known nets on printed ruling (`training/grid_eval/`): plain paper 20/20 matches, ruled 84/90, grid 57/90. A stroke-width filter reached 89/90 and 65/90, a pen-level filter 84/90 and 66/90, but on 84 real val photos both delete most thin wires (median ink kept 0.52 to 0.72), so neither is switched on. Real-photo cost of grid paper stays unmeasured until B5/B6.
- [x] **B3.** Learned polarity vote ([ADR-0015](docs/adr/0015-learned-polarity-vote.md), [polarity-learned.md](docs/research/polarity-learned.md)). Rotation labels give exact direction for 6,292 crops. On the 5 held-out test drafters (ground-truth boxes and axis): learned answers 90% with 0 wrong of 1,496, geometry answers 34% with 43 wrong; polarized capacitors, unreadable by geometry, are answered 80%. Wired into `assign_terminals`; on 40 val photos through the real detector and tracer, polarity questions fell 71 to 26 (12 ms per photo). **Caveat:** an estimated 0.5% of symbols could still get a confident wrong answer when the tracer picks the wrong axis; to be checked on real photos (B6).
- [x] **B4a.** Detected crossover boxes are used in the wire tracer: ink inside the box is erased, the stubs that end at it are paired straight through (left-right, top-bottom), and a junction dot or blob inside the box adds a "connect or just cross?" question. Golden tests: a tight 10 px hump that the old tracer shorted (all 4 terminals joined) is now two nets; plain crossing; dot conflict; box with no clear stubs. **Only tested on synthetic drawings so far**, not yet on real photos (needs B6 or a netlist-labelled set).
- [x] **B4b.** A gap bridge is rejected if the straight line passes through a component box (`segment_hits_box`); unit-tested on the geometry and on a drawing with a resistor between two wire ends. Real-photo effect not measured yet.
- [x] **B4c.** Wire failures from B6 diagnosed and the main one fixed ([b4c-wire-failures.md](docs/research/b4c-wire-failures.md)): a stroke ending beside another wire now joins it (`touch_px`). Real-photo exact match **28/40 with ground-truth boxes (was 25), 24/40 full pipeline (was 23)**; optimistic because these were the photos studied. Faint-pen hysteresis tried and rejected.
- [x] **B5a.** Draft reference netlists for real photos ([b5-dev-set.md](docs/research/b5-dev-set.md)): 40 CGHD photos, 11 drawings, 9 circuits in `eval/datasets/dev/` (16 photos from dev drafters, 24 from train drafters for wire tracing only; 28 plain, 8 ruled, 4 grid), terminal-pair labels via `devset.pairs`, tools and 11 tests. **Small, easy and labelled by one AI annotator**; the dataset's rotation labels confirm my reading of all 3 diodes/LEDs.
- [ ] **B5b.** A human second annotator checks a sample of the drafts and the agreement is recorded `[!]` needs you (about 20 minutes with the overlays)
- [x] **B6.** Netlist exact-match measured on the 40-photo draft dev set ([b6-real-dev-results.md](docs/research/b6-real-dev-results.md), `eval/real_dev.py`): **full pipeline 23/40 = 57.5% (95% CI 42 to 71)**, relaxed 65%, pair F1 0.91; with ground-truth boxes 25/40 = 62.5%. All GT-mode failures are wire-structure errors (none polarity) and every one raised a "dangling wire" question. Plain paper 20/28, ruled 3/8, grid 0/4 (confounded by circuit). Labels are one annotator's draft, so this is not a verified result.
- [~] **B7** (parked 2026-12-12; step 1 measured and not passed, steps 2 to 4 shipped): paper-line lattice detector `perception/lattice.py`. Dev 38/40 kind right (threshold tuned there); unseen: 13/16 ruled/grid found, 6 false alarms among 49 simple photos. Detector only measures; pipeline unchanged. Step 1b (synthetic): wire recall 1.00, false ink 0.80-0.90 vs bar 0.02; best stand-in 0.22. Real photos (4, hand-traced draft): recall 1.00, false ink 0.45-0.74. Step 2 (tracer drops ruling by geometry): full exact 24 to 27 of 40. Step 3 (grid dashes): 28 of 40.

### Phase C: make it a product (days 15–21)
- [x] **C1.** Real LLM run of the verbalizer and tutor (Gemini, 10 planted circuits and one claim): 10 of 11 explanations and 19 of 24 hints came from the LLM, the rest were rejected by the validator and replaced by templates
- [x] **C2.** End-to-end test written and passing (`tests/e2e/`, real detector and photos, no LLM). Skipped on machines without the model and CGHD photos
- [x] **C3.** Real ngspice tested inside the API container: same verdict as the fallback on all 135 test circuits, currents within 2.7% below 0.3 A (8.9% for an LED with no resistor)
- [~] **C4.** Container, `fly.toml` and [docs/deploy.md](docs/deploy.md) ready; tracing code in place, not checked against LangSmith. `[!]` hosting needs your sign-in
- [ ] **C5.** Gate G3: real phone photo to result within the latency budget

### Phase D: prove it and write it up (days 22–30)
- [ ] **D1.** Real photo test set, kept in `eval/`, never uploaded `[!]` needs real drawings from you
- [ ] **D2.** Fill in and freeze `eval/preregistration.md`, tag `eval-v1`
- [ ] **D3.** Run the test evaluation once, with confidence intervals, results by difficulty, and a failure breakdown
- [ ] **D4.** Pilot with students, usability survey, consented sketch collection `[!]` needs you and the students' consent
- [ ] **D5.** Gate G4: feature freeze
- [ ] **D6.** Demo video and landing page
- [ ] **D7.** Thesis chapters
- [ ] **D8.** Buffer, rehearsal

### Backlog (not scheduled)
- [ ] Plan for the weak classes: DC source, lamp, switch, battery, polarized capacitor (after B6 shows how much they hurt netlists)
- [ ] Numbered-overlay prompt for VLM value reading (low priority)
- [ ] Another retrain, only if the second look leaves a class badly short
- [ ] Circled symbols (needs real circled data or circled negatives; synthetic copies backfired)

**Cut order if we fall behind:** live in-browser boxes, then Sheets export, then the teacher dashboard. **Never cut:** the B0 baseline, the planted-error test set, the verbalizer validator, abstention, the preregistration freeze.

---

## 4. Known problems

| # | Problem | State |
|---|---|---|
| 1 | LED recall 0.55 against the 0.75 gate. Second look tried (B1): reads LED vs diode well but cannot find LEDs the detector never proposes (circled, no box). Needs real student-style LED data (D1) | open, not solved by B1 |
| 2 | Weak classes: DC source 8% found, switch 42%, lamp 47%, battery 57%, polarized cap 61% | open, backlog |
| 3 | Circled symbols read as `other` | open, synthetic fix failed |
| 4 | Val is thin: all 60 val LEDs come from only 2 people (drafters 21 and 22) | open, step B1c |
| 5 | Detector trained only on CGHD, never measured on student phone photos | open, step D1 |
| 6 | ngspice not installed on Windows; it runs in the container and in CI | **closed 2026-12-12** (C3) |
| 7 | LLM parts run with real Gemini. Reading values and polarity with it is tried on one clean drawing only, not on real photos | partly open |
| 7b | Gemini free tier: a model starts refusing (429) after about 15 quick calls. A second model now answers then, but several students at once can still run out and get template text | partly open, before the pilot |
| 8 | Pipeline never run on real phone photos | open, step C5 |
| 9 | Retrains are slow (the 1024 px run took 3 h 18 min measured, plus a queue wait that was never measured) and the Kaggle GPU queue is unpredictable | accepted, retrain only with evidence |
| 10 | Nothing pushed to a remote; no backup | **fixed 2026-12-09**: pushed `main` to `origin` (github.com/nabeelali0707/circuitSight) |
| 11 | Hump (bridge) crossovers are read as connections, shorting two nets; detected crossover boxes are ignored | fixed in code (B4a) on synthetic drawings; real-photo check still open |
| 12 | Grid and lined paper lines may be read as wires | measured on synthetic drawings (B2): costs about a third of matches on dense grid, little on ruled; no safe filter found; real-photo size unknown until B6 |

---

## 5. Decisions log

| Date | Decision |
|---|---|
| 2026-12-08 | Optocoupler LEDs labelled `other` (ADR-0011) |
| 2026-12-08 | Train and run at 1024 px (CPU p50 148 ms) |
| 2026-12-08 | LED threshold 0.45, diode stays 0.35 |
| 2026-12-09 | Circled-LED copies tried, not adopted (ADR-0012); active model stays `0e5f260a` |
| 2026-12-09 | Gate G1 failed on LED: hybrid second look on look-alike families, local classifier → VLM → ask (ADR-0013) |
| 2026-12-09 | Local second-look classifier: auto-accepting low-score calls is unusable (0.77 at 59 false LEDs), but as an ask-only policy it reaches 0.78 right-or-asked with 16 false auto-accepted LEDs and 0.52 questions per photo. Decision: adopt ask-only, wire it in (B1b) (see ADR-0013 outcome note) |
| 2026-12-12 | Ask the student for values that cannot be read; never show or judge by an assumed value (ADR-0016) |
| 2026-12-12 | First deployment: one machine, SQLite on a volume, Fly.io and Vercel (ADR-0017) |

---

## 6. Only you can do these

- Put API keys in `.env` (I never type keys)
- Sign in to Kaggle and Chrome when asked
- Provide real hand-drawn photos for the test set; arrange the pilot and consent for minors
- Create the Fly.io account (asks for a payment card) and sign in to Vercel

---

## 7. Related-work summary (2026-12-09)

Read: circuit-reader (AGPL), CircuitVision (Apache-2.0), MLEE-LTSPICE (no licence found), the Wang et al. hand-drawn parsing paper (code for research only), mputak (no licence). Their ideas are in the roadmap: learned polarity predictor (B3), second look (B1), wire changes (A3, B4), ruled-paper filtering (B2), evaluation habits (B5, D3). Nobody reports LED vs diode numbers, so there is no recipe to copy for our main problem. Our detector (mAP@0.5 0.68 on a drafter-held-out split) is level with the best recent paper (0.707 on public CGHD, different split).

---

## 8. Update log (newest first)

- 2026-12-18: **What-if on phone size** (375 px, desktop browser). An unread lamp value showed as "3.20 kΩ" on the what-if slider; it now shows "?" until the student picks a value. Schematic parts were hidden from screen readers and ignored the Space key; fixed. The tutor chat was not checked (the test circuit has no error).
- 2026-12-18: **Checkpoint allowlist** now used by the CLI, the eval runner and the tests, so resume after a question is tested with it. **MCP timeouts measured:** a server answers `initialize` in about 3 s alone and about 10 s with 12 starting at once; other servers timed out in the same sessions, so the likely cause is laptop load at start (not proven), with nothing to fix in our code.
- 2026-12-17: **Phone layout** (checked at 375 px in the desktop browser, not on a real phone). The progress steps now wrap so all seven show. The clean schematic drew a one-lamp loop flat (part direction came from the box shape, now from the terminals) and its text was too small. The MCP servers timed out again at a later session start, so the `--no-sync` change is not enough; cause still open.
- 2026-12-17: **Gemini limit.** The limit is per model, so `gemini-3.1-flash-lite` now answers when the main model is out of quota or overloaded. 24 back-to-back explanations: 22 from the LLM (the two misses were 503, before the backup covered 503 too). The MCP servers connected at the start of a new session, so the start-up fix holds.
- 2026-12-14: **MCP servers.** `circuit-sim` and `mastery-log` had timed out (30 s) at the start of a Claude Code session. By hand both answer in 4 to 7 s. `.mcp.json` now skips the package check at start (`uv run --no-sync`; run `uv sync` once after cloning). Likely cause was a busy machine; not proven, to be confirmed in the next session.
- 2026-12-13: **C1, first real LLM run (Gemini).** It found four bugs the fakes had hidden: the default model name no longer exists; the JSON schema dropped the field called "title", so every explanation failed; the LLM called a lamp an LED (parts now go with their kind, and the validator rejects the wrong word); "Give me a hint" was taken as asking for the answer. Raw field names and solver noise are also kept out of the text. In the browser: 9 V and polarity read without questions, feedback and tutor from Gemini.
- 2026-12-12: **CI had never run.** The workflow file was invalid, so every push so far showed a failure without starting a job. Fixed; the first real run passed on GitHub (API with ngspice, and web) on commit `f9245a8`.
- 2026-12-12: **API container.** Photo to first result in 1.5 to 2.5 s on this laptop (2 CPUs, 2 GB limit) with real ngspice; claim, tutor, what-if and delete all answered. Docker Desktop did not start because of dead socket files; its `run` folder was renamed to `run.stale-20261212`.
- 2026-12-12: **Privacy and safety.** Photos, results and chats are erased after 30 days; "Delete my data" on the first page; rate limits; a fixed warning when a student mentions mains voltage (docs/16 asked for it, it was missing). Git history scanned: no keys, no photos.
- 2026-12-12: **Values and bulbs.** Without a key the app now asks for each written value. Lamps and LEDs glow when current flows. Numbers that rest on an assumed lamp resistance are no longer shown or used against the student (C04, C05, C10, claims). The planted-error circuit `switch_lamp_6v` got a drawn lamp value for this reason.
- 2026-12-12: **Tried in the browser with the real API.** Claims, tutor, what-if and delete work on a drawn lamp circuit and one real photo (9 V, 100 and 480 ohm: 15.5 mA, correct). Found and fixed: the second upload hung on "Uploading…", the polarity question showed no mark, a what-if did not change the schematic. 40-photo score unchanged (28 exact, 34 relaxed).
- 2026-12-12: **Web app on the real API, locally.** One photo: upload, polarity question, simulate, note shown, no console errors. Component values written on the drawing (9 V, 100 ohm) are not read without a VLM key, so claims cannot be checked yet. Tutor and what-if not tried in the browser.
- 2026-12-12: **C2, first full run through the API.** Only 6 of 40 dev photos got through: the blur gate (threshold 60, never tuned) rejected 32 readable photos. Now 8, chosen with `eval/blur_gate_probe.py` (blurred copies of the same photos): 39 of 40 complete, 1 abstains. One blurred copy gave a wrong netlist with no question at scores 5.8 and 1.1, both now rejected. Real phone blur not yet tested.
- 2026-12-12: **Two false "open circuit" errors fixed (C06).** An unread battery value was simulated as 1 V, too low for any LED; a series capacitor was reported as a missing path. On the 40 reference netlists C06 went from 30 to 12, all with a switch simulated as open. 2 new tests. LangGraph checkpoint-type warning: fixed (allowlist in the API, and since 2026-12-18 in every checkpointer).
- 2026-12-12: **B7 step 4, terminal attach.** The diode anode failed because a tiny dash crumb counted as a rival wire. Crumbs under 20 px are now ignored. Dev: GT-box exact 33 to 34 of 40; full pipeline unchanged (28 exact, 34 relaxed), no silent wrong. 389 tests pass.

- 2026-12-12: **B7 step 3, grid paper.** Cause: grid lines turn into thousands of thin dashes that get bridged and grab terminals. Now dropped on such pages (`ruling.remove_dashes`). Dev: full exact 27 to 28, relaxed 33 to 34, grid 1/4 to 2/4, no silent wrong. Only one grid drawing tested.

- 2026-12-12: **B7 step 2.** Tracer now erases printed ruling lines (long straight strokes that leave the drawing and reach the photo edge; `perception/ruling.py`). Dev set: GT-box exact 31 to 32 of 40, full pipeline exact 24 to 27, relaxed 30 to 33, still no silent wrong. Grid paper unchanged (dashed lines not found). Settings chosen on the dev set, so optimistic. 4 new tests, 386 pass.

- 2026-12-12: **B7 step 1c, real wire recall.** Hand-traced (draft, by eye) wires on 4 ruled/grid photos. Shipped ink mask: wire recall 1.00 on all four, but 45-74% of its ink is not wire. A whole-image pen filter cuts that to 22-60% yet loses wire on one photo (recall 0.84). Not adopted. Recall is not the problem; printed-line ink is.

- 2026-12-12: **B7 step 1b, wire recall.** On synthetic thin-pen scenes (only place with pixel truth) the shipped ink mask keeps 100% of wire but 80-90% of its ink on ruled/grid paper is printed line (bar: 2%). Pen level taken from the whole image cut that to about 22% with no wire loss; not adopted. Real-photo recall unmeasured (needs hand-traced wires).

- 2026-12-12: **B7 step 1.** Searched the web: no better public photo set than CGHD, which I already have (no download). Built a paper-line detector (measure only). Dev 38/40, 16 hand-checked unseen ruled/grid photos in `data/lattice_probe/` (git-ignored): found 13/16. Misses on pale ruling, false alarms on shadow. Not enough to continue the plan blindly.

- **2026-12-11:** Terminal placement: a terminal with no wire nearby now looks in the strip out of its box edge (`strip_reach_px`). Ground-truth-box exact 28 to 31 of 40; full pipeline unchanged (24 exact, 30 relaxed). Three new tests.
- **2026-12-11:** Fixed the duplicate capacitor box (plain and polarized fired on one symbol): full pipeline relaxed matches 27 to 30 of 40, pair F1 0.94; strict exact unchanged at 24. Two new tests.
- **2026-12-10:** B4c: found why wires failed on real photos; a stroke that ends beside another wire now joins it. Exact match on the 40-photo draft set: 28/40 with true boxes (was 25), 24/40 full pipeline (was 23). Hysteresis for faint pen rejected (hurts grid paper).
- **2026-12-10:** B6 done: real-photo netlist exact-match 23/40 = 57.5% (CI 42 to 71) full pipeline, 25/40 with ground-truth boxes; labels are a single-annotator draft. Failures are all wire structure and were all flagged by a question. Scorer `eval/real_dev.py` plus 9 tests.
- **2026-12-10:** B5a: draft reference netlists for 40 real photos (11 drawings) with numbered-box overlay tooling and 11 tests. Only 2 pure-DC circuits exist among the dev drafters, so 24 photos come from train drafters and are for wire tracing only. Second annotator (B5b) still to do.
- **2026-12-10:** B2 done, negative result: grid paper costs about a third of synthetic matches (grid 57/90, ruled 84/90) but the filters that fix it on synthetic drawings (stroke width, pen level) delete thin wires on real photos, so none is adopted. Harness kept in `training/grid_eval/`.
- **2026-12-10:** B3 done: learned polarity CNN from CGHD rotation labels (ADR-0015). Test drafters: 90% answered, 0 of 1,496 wrong vs geometry 34% answered, 43 wrong. Wired in; 11 new tests. Wrong-axis risk estimated at about 0.5% of symbols, not yet measured end to end.
- **2026-12-10:** B1e done. New Kaggle model is not better than the old one on the same photos (false LEDs doubled, diode recall down), so the old detector stays. Kaggle's higher LED recall came from the added easy drafters d9 and d24. Wired second look on the fair group: 0.72 LEDs right-or-asked at 0.46 questions per photo.
- **2026-12-10:** Kaggle Version 4 done (3 h 23 min). New val: mAP 0.698, LED recall 0.738, diode recall 0.692, G1 still FAIL. Not comparable with the old model until both run on the same photos (B1e); needs the owner's OK to download the new ONNX. Also pushed 4 commits up to `0335688`.
- **2026-12-10:** B4a and B4b done in `wires.py`: crossover boxes pair stubs straight through (with a question when a dot conflicts), and bridges can no longer run through a component box. 6 new golden tests, whole suite 344 pass. Synthetic drawings only so far.
- **2026-12-10:** Kaggle Version 3 failed after 883 s at my own dataset check: the notebook counts image files (train 2,416 = 2,021 + 395 LED copies), I had expected 2,021. Data itself was fine (all other checks matched). Notebook fixed, re-imported, **Version 4 started**.
- **2026-12-09:** Pushed 5 commits to origin (up to `e61e13c`) after the owner's yes.
- **2026-12-09:** B1b done: second look is in the pipeline (ONNX classifier, ask/accept/drop, `none` answer). 338 tests pass. B1e added for the full re-score.
- **2026-12-09:** B1c done (explicit drafter split, ADR-0014). B1d code done and tested (41 training tests pass); notebook imported and **Version 3 queued on Kaggle**.
- **2026-12-09:** LED research: web, Ultralytics docs, CGHD record, ChatGPT and DeepSeek; tiling and other-box tests on val. Plan written; steps B1c and B1d added.
- **2026-12-09:** B1 done (measured, not adopted); A4 and A5 done; related-work note and second-look results written; scripts added under `training/second_look_*`.
- **2026-12-09:** A3 done: wire tracer gaps listed; crossover boxes unused (hump crossovers become shorts) is the top one; B4 split into B4a–B4c.
- **2026-12-09:** A1 done (ADR-0013, G1 fallback); A2 done (CGHD rotation labels exist and track direction, so B3 is feasible).
- **2026-12-09:** created this file; rewrote the roadmap with the related-work items; circled-copies result recorded; weak-class numbers measured.
