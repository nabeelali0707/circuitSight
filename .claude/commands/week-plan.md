---
description: Plan today's work from the 30-day roadmap and current repo state
argument-hint: <day-number>
---
Today is Day $ARGUMENTS of the CircuitSight 30-day build.

1. Read `CLAUDE.md`, `docs/12-roadmap-30-days.md`, and the last two entries of `docs/devlog.md` (create the file if it's missing).
2. Inspect the repo to see what already exists versus the roadmap for Days 1..$ARGUMENTS.
3. If a gate (G1–G4) falls on or before today and hasn't been decided, tell me first, with the metric it needs and how to compute it.
4. Produce a plan for today: 3–6 concrete tasks, each with the files to touch, the tests to write first, and a done-criterion. Flag anything at risk of slipping and propose a cut from the scope-cut order.
5. Don't start coding until I approve the plan.
