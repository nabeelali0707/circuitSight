# 10 — Frontend and UX Spec

**Stack:** Next.js (App Router) + TypeScript + Tailwind. State with Zustand or React context. SVG for every overlay (crisp at any zoom, easy to animate). Mobile-first: most students use a phone.

## 1. Screens
### 1.1 Capture (`/s/[sessionToken]`)
- Full-screen camera (`getUserMedia`, rear camera) with a page-outline guide and live tips ("Move closer", "Too dark"). The tips come from a cheap client-side check: canvas brightness, plus blur via Laplacian variance in a small WASM/JS function.
- **Optional live boxes (stretch, high wow):** run the YOLO26n ONNX model in the browser with `onnxruntime-web` on downsampled frames, a few times per second. It draws faint boxes before capture. Measure the frame rate on a mid-range Android phone before promising it. If it's too slow, show boxes only after upload.
- "Upload photo" alternative.
- **Claims box:** "What do you think happens?" with chips: `V across R2 = __ V`, `Current = __ mA`, `LED is ON/OFF`.
- Big **Check my circuit** button.

### 1.2 Analysis (`/s/[token]/sub/[sid]`) — the wow screen
**Layout:** split view. On phones, swipe between them.
- **Left — Your sketch:** the warped photo with an animated overlay as SSE events arrive:
  1. a scanning shimmer (`quality_gate`)
  2. boxes pop in per component, coloured by class, with confidence badges (`detect`)
  3. polarity arrows appear on LEDs, diodes and sources (`polarity`)
  4. wires light up net by net, each net in its own colour (`netlist`)
  5. red pulses on violating components (`checks`)
- **Right — Clean schematic:** the redrawn SVG with node-voltage labels (e.g. `N2 · 4.8 V`) and current arrows whose thickness scales with |I|.
- **A progress rail** at the top lists the pipeline stages with ticks and millisecond timings. This doubles as a visible "how it works" for the demo.
- **Feedback cards** below: each card has
  - a title and explanation (the verbalizer output)
  - an **"Evidence"** expander showing the raw numbers from `evidence` (e.g. "As drawn: 0.0 mA, flipped: 14.9 mA")
  - a **"Why do I see this?"** link → the check description

  Hovering a card highlights the components involved on both panes.

### 1.3 Confirmation sheet (human-in-the-loop)
- A bottom sheet that appears on `confirmation_required`. It shows each question with a **zoomed crop** of the region and large option buttons ("Connected ●" / "Just crossing ╋"; "LED points ➜ / ⬅").
- There are at most 3 questions. A copy line explains: "I wasn't sure — your answer helps me read your drawing correctly."

### 1.4 Tutor panel
- A chat-like panel tied to one violation at a time. A hint-level indicator (4 dots) is visible to the student.
- Action buttons: `I think I know`, `Give me a hint`, `Show the answer` (enabled from L3), and `Redraw & recheck` (opens the camera with the previous photo as a ghost overlay for alignment).
- After a redraw: a diff banner ("✔ D1 fixed · ⚠ new: R1 is bypassed").

### 1.5 What-if sliders
- Tap any resistor or source on the clean schematic → a slider (log scale for R). Releasing it calls `/counterfactual` (debounced 150 ms), and the voltages and currents animate.
- A "Flip" button on polar components → a counterfactual flip. This is how students *discover* the C04 evidence themselves.

### 1.6 Teacher dashboard (`/t/[classId]`)
- A heatmap of skills × students (mastery p), showing pseudonymous IDs (the teacher maps IDs to names offline or in their own system).
- Top 5 violations this week, with example thumbnails (consented only).
- An "Export CSV" button and a "Generate warm-up" button (calls the agent + MCP, verified questions).

> **Implementation note (v1, `apps/web`):** Next.js 16 App Router + Tailwind 4, no state library (a reducer over SSE events in `src/lib/useAnalysis.ts`; `GET /v1/submissions/{sid}` is the source of truth once the stream ends). Built: home (pseudonymous `stu_…` id in localStorage, no names), capture (rear camera via `getUserMedia` with live brightness/contrast/blur tips, upload fallback, claim chips, ghost of the previous drawing on redraw), analysis (progress rail with server timings, SVG overlay on the warped page from `GET /v1/submissions/{sid}/image`: scan shimmer → boxes with confidence → polarity arrows → nets drawn net by net → pulsing violations; clean schematic placed from the sketch positions on a 40 px grid with node-voltage labels and current arrows scaled by |I|; phone tabs between panes), confirmation sheet (zoomed crop per question, readable labels for option codes, free text for unreadable values), feedback cards (evidence expander, "why", hover highlights both panes), tutor panel (4-dot hint level, answer unlocked from L3, redraw), what-if (log slider for R, linear for V, flip, toggle; 150 ms debounce), redraw diff banner, and the §4 empty/error states. Not built yet: live in-browser boxes (`onnxruntime-web`, stretch), the teacher dashboard (needs class/roster endpoints), Urdu strings. `scripts/dev_stub_api.py` serves a canned perception result for UI work until the detector exists.

## 2. Visual language
- Net colours: a colour-blind-safe categorical palette (e.g. Okabe–Ito). Ground is always grey.
- Error = red outline pulse; warning = amber; info = blue. **Never rely on colour alone**: add icons (✖, ⚠, ℹ) and text.
- Fonts: system UI stack for speed. Monospace for values.
- Motion: ≤ 300 ms per stage animation, with a reduced-motion preference respected.

## 3. Accessibility
- All overlays have text equivalents (a list of components and nets under the image for screen readers).
- Buttons ≥ 44 px. Contrast ≥ WCAG AA.
- Language: short sentences, level-appropriate; an Urdu translation layer is planned for v1.1 (keep strings in `messages/en.json`).

## 4. Empty and error states
| State | Copy |
|---|---|
| needs_retake | "I can't read this photo yet — {specific tip}. Try again?" + an example good photo |
| abstained | "Parts of this drawing are unclear to me (highlighted). I'd rather not guess. Can you redraw these bits more clearly?" |
| no violations | "I couldn't find any problems in the parts I could check ✔ (checked: {list}). Not checked: {skipped checks + reason}" |
| sim unavailable | "Structure looks OK, but I couldn't run the numbers this time." |

## 5. Performance targets (design targets; measure)
- Time to first box on screen: < 2 s after upload on a good connection.
- Full analysis: see the budgets in [15-observability-and-cost.md](15-observability-and-cost.md).
- JS bundle for the capture page: < 300 KB gzipped without `onnxruntime-web`. Load the model lazily.
