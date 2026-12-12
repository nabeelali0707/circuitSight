# 07 — LLM Layer: Constrained Verbalizer, Socratic Tutor, Mastery

## 1. Where LLMs are used (and where they are not)
| Use | Model class | Why an LLM | Guardrail |
|---|---|---|---|
| Polarity crop vote | Fast VLM (Flash-class) | Hard to hand-code reliably for messy symbols | Mirrored second vote + geometry vote; abstain on disagreement |
| Value / switch crop read | Fast VLM | Handwriting OCR | Schema output; parse with a deterministic unit parser; confidence threshold |
| Claim parsing fallback | Small LLM | Free-text student claims | Schema; shown back to the student for confirmation |
| Verbalizing violations | Strong LLM | Clear, kind, level-appropriate language | **Truth contract validator** (below) + template fallback |
| Socratic hints | Strong LLM | Adaptive dialogue | Hint-level policy + validator + BEA-rubric eval |
| **NOT used for** | — | detection, wire tracing, netlist, simulation, deciding what is wrong | — |

All calls go through `app/llm/client.py`:
- provider adapter (Anthropic / Google / OpenAI), structured output with Pydantic schemas
- `temperature=0` for eval
- retries, a response cache keyed by `(model, prompt_version, input_hash)`
- a LangSmith run per call

## 2. The truth contract (constrained verbalizer)
**Input:** `violations: list[Violation]`, student level (`o_level|a_level|fsc|uni`), language (`en`, later `ur`).

**Output schema:**
```python
class FeedbackMessage(BaseModel):
    violation_id: str            # must exist in input
    title: str                   # ≤ 8 words
    explanation: str             # ≤ 60 words, no solution reveal at hint level < 4
    concept: str                 # misconception name, from skills.yaml labels
    numbers_used: list[str]      # every number appearing in explanation, verbatim

class FeedbackBundle(BaseModel):
    messages: list[FeedbackMessage]
    overall: str                 # ≤ 30 words; must not introduce new issues
```

**`validate(bundle, violations)` — deterministic checks:**
1. The set of `violation_id`s in the messages ⊆ the input IDs, and every `error`-severity violation is covered.
2. Every number found in `explanation` and `overall` (regex for numbers with optional units) is in `numbers_used`, and each one matches a value in that violation's `evidence` after unit normalization (±0.5% rounding tolerance).
3. Component IDs mentioned (regex `\b[RDVCSL]\d+\b`) ⊆ the violation's `components`.
4. A banned-phrase list for solution reveals at low hint levels (e.g. "flip it", "rotate the LED", "should be connected to") → only allowed at L4.
5. `overall` contains no component ID or number that is absent from all violations.

> **Added 2026-12-13:** text that calls a part something it is not (an LED for a lamp) or shows a raw evidence key (`I_D_as_drawn_mA`) is rejected too. The prompts receive `component_kinds`, and evidence below 1e-6 is sent as 0.

On failure → regenerate once with the validator errors appended → on a second failure → use **template messages** from `checks.yaml`. The ablation "no validator" measures how often the raw LLM breaks the contract (expected to be non-trivial, mirroring paper K's motivation).

## 3. Socratic hint policy (`llm/tutor.py`)
Hint levels follow the BEA 2025 dimensions (mistake identification → location → guidance → actionability):
| Level | Reveals | Example (C04 reversed LED) |
|---|---|---|
| L1 Identify | That there is an issue, and the area | "Something stops current through the right-hand branch. Look near D1." |
| L2 Locate + concept question | The component and the concept, as a question | "Which terminal of an LED must be at the higher voltage for it to conduct? Which one is higher in your drawing?" |
| L3 Targeted hint with evidence | The computed evidence | "As drawn, the LED's anode sits at a lower voltage than its cathode, so 0 mA flows. If it pointed the other way, about 15 mA would flow." |
| L4 Reveal | The fix | "Reverse D1 so its triangle points from N2 toward N3." |

- **Escalation:** start at L1 (or L2 for `uni` level). On a wrong or partial reply → +1 level. On "just tell me" before L3 → one sentence on why hints help, then L3. Max 6 turns per violation.
- **Reply classification** uses a small LLM with schema `{label: correct|partial|wrong|asks_answer|off_topic, rationale}`. The rationale is logged but never shown.
- **Redraw:** the new submission's violations are diffed against the old ones:
  - resolved → praise + a mastery update
  - persisting → continue at the current level
  - new → "Fixed D1! But now R1 is bypassed..."
- **Multiple violations:** handle them in root-cause order (`checks.yaml` priority), one at a time.

> **Implementation note (v1):** `llm/tutor.py` is a deterministic state machine (`start` / `step`), checkpointed as JSON in the `tutor_states` table with every turn in `tutor_turns`, instead of a separate LangGraph `tutor_graph`. The flow is the one in docs/04 §6. The LLM only phrases hints (`prompts/tutor_hint.md`; evidence is withheld from the prompt below L3) and labels replies (`prompts/reply_classify.md`, student text fenced as data). Every LLM hint must pass `validate_hint`: ≤ 50 words, at most one question, no numbers below L3, plus the verbalizer's `validate()` for that one violation at the current level. Otherwise the tutor falls back to the catalogue: L1 a generic "look near X", L2 the check's `question`, L3 the check's `template` plus "What does that tell you?", L4 the check's `reveal` (`config/checks.yaml` v2). A unit test checks that every fallback passes the validator at every level. Without an LLM, replies are labelled `partial` (never `correct`), so the tutor escalates gently and the redraw decides. `diff_violations` gives resolved/persisting/new for redraws. API: `POST /v1/submissions/{sid}/tutor {text}`; empty text opens the conversation.

## 4. Mastery tracking (`mastery/bkt.py`)
- **Skills** (`mastery/skills.yaml`): `circuit_continuity`, `grounding`, `short_circuit`, `diode_polarity`, `current_limiting`, `source_polarity`, `component_polarity`, `ohms_law`, `voltage_divider`, `series_parallel`, `power`.
- **Observations:** each finished violation-episode yields one observation per skill:
  - `correct` if no violation for that skill was present in a circuit where the skill was *exercised* (e.g. any circuit containing an LED exercises `diode_polarity`)
  - `incorrect` if a violation fired
  - credit for a self-fix at L1–L2 = 0.5 correct (configurable)
- **Standard BKT update** with per-skill parameters `p_init, p_learn, p_guess, p_slip` (start with defaults 0.3/0.15/0.2/0.1; these are placeholders, not fitted, and the thesis must say so). Fitting needs far more data than a 30-day pilot provides.
- **Storage** through `mastery-log-mcp.record_attempt` ([08](08-mcp-servers.md)). The teacher dashboard reads aggregated mastery.

## 5. Prompt files (`prompts/`)
Each prompt has front-matter `id`, `version`, `model_hint`, `schema`. See:
- [prompts/polarity_crop.md](../prompts/polarity_crop.md)
- [prompts/value_crop.md](../prompts/value_crop.md)
- [prompts/verbalizer.md](../prompts/verbalizer.md)
- [prompts/tutor_hint.md](../prompts/tutor_hint.md)
- [prompts/baseline_single_vlm.md](../prompts/baseline_single_vlm.md) (evaluation baseline only)

## 6. Tutor quality evaluation (H5, exploratory)
- Sample 60 (violation, hint) pairs from the system and 60 from an unconstrained VLM baseline (same photos, the baseline asked to "give helpful feedback without revealing the answer").
- Two raters (you plus a physics teacher) score blind, each on a 1–3 scale per BEA dimension (identification, location, guidance, actionability), plus a binary "contains a false claim".
- Report Cohen's κ, mean scores, and the false-claim rate. Treat it as exploratory: small n, and one rater is the builder.
