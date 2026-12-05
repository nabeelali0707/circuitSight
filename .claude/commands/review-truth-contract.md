---
description: Audit changes for violations of the checker-is-truth contract
---
Review the current diff (`git diff main...HEAD`) against the CircuitSight truth contract in `CLAUDE.md` and `docs/adr/0006-truth-contract-validator.md`.

Check and report (pass or fail, with file:line):
1. Can any code path show the student an error that didn't come from a `Violation`? Trace from the verbalizer, tutor, API responses and frontend rendering.
2. Does every LLM output path go through `validate()` (or the template fallback)?
3. Are numeric and component whitelists still enforced, including unit conversions?
4. Are perception uncertainties ever turned into student-facing errors without HITL confirmation?
5. Did any prompt change without a version bump?
6. Were thresholds or the preregistration edited after the freeze?
7. Do any logs or traces contain image bytes, names or API keys?

End with a verdict: SAFE TO MERGE, or BLOCKED (list the blockers).
