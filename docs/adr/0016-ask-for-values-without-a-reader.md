# ADR-0016: ask for component values when they cannot be read

**Status:** Accepted (2026-12-12). Extends ADR-0004; changes the "at most 3 questions" rule of ADR-0004 and ADR-0013 for value fields only.

**Context:** Without an LLM key no value label is read, so no numeric check and no claim such as "V(R1) = 3 V" can be judged. Even with a key some labels stay unreadable. Values counted as risk, so a drawing with five unread labels plus one polarity question went over `hitl_max` and was abandoned.

**Decision:**
1. When no reader is configured, the server asks for the value of every part that has a label next to it (`ask_values`, on in `PipelinePerceiver.from_env`, off for the evaluation scripts, whose metrics count questions).
2. A missing value never counts towards the abstention risk: the numeric checks that need it are skipped, so it cannot produce a wrong verdict.
3. Value questions do not use up the three-question limit and may be left empty.
4. Numbers that rest on an assumed value are not shown to the student and never contradict a claim. For lamps without a resistance the claim is simulated at two resistances and skipped if the answer changes.

**Consequences:** The app is useful with no LLM key at all. The student types values that a VLM would otherwise read.

**Alternatives:** local OCR (another model to validate, weak on handwriting); skipping values silently (the previous behaviour: claims were ignored without telling anyone).

**Update (same day):** rule 4 also covers the checks. C05 is skipped when the LED current depends on an assumed lamp resistance. C04, C10 and the on/off claim keep their verdict, which holds at any resistance, but use `template_assumed` in `config/checks.yaml`, a wording without numbers.
