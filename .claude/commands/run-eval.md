---
description: Run the benchmark on a split and write a report
argument-hint: <dev|test> [system ids]
---
Run the CircuitSight evaluation: $ARGUMENTS

1. If the split is `test`: verify `eval/preregistration.md` is frozen (it has a "Frozen at commit" line, and that commit is an ancestor of HEAD) and that `eval/splits/test.sha256` matches the files on disk. If either check fails, **stop** and tell me. Do not run on test.
2. Record versions: git commit, detector weights hash, prompt versions, `checks.yaml` hash, LLM model IDs, date.
3. Run `uv run python -m eval.run --split <split> [--system ...]` with temperature 0 and caching on.
4. Write `eval/reports/<split>-<date>.md` with:
   - a metrics table with 95% bootstrap CIs (see `docs/11-evaluation-protocol.md` §4–5)
   - per-error-type recall, the risk–coverage numbers, latency and cost
   - 5 failure cases with stage attribution
5. Compare with the previous report for the same split and highlight regressions.
6. Never edit thresholds or prompts during a test-split run.
