# ADR-0006: Deterministic validator gates all LLM feedback

**Status:** Accepted

**Context:** Paper K constrains its VLM so it cannot fabricate errors the checker did not find. Prompt instructions alone are not a guarantee.

**Decision:** Every verbalizer and tutor output passes `validate()`:
- violation-ID subset and coverage
- a numeric whitelist against the evidence (unit-aware)
- a component-ID whitelist
- banned solution phrases below hint level L4

On failure, regenerate once, then fall back to templates. The ablation "no validator" is part of the evaluation.

**Consequences:**
- (+) Verifiable "never invents an error" claim; measurable contract-violation rate.
- (−) Occasionally stiffer language (template fallback). This is acceptable.
- (−) Regex-based number extraction needs careful tests (units, decimals, "1k").
