---
description: Scaffold a new circuit constraint check end to end
argument-hint: <CHECK_ID> <short description>
---
Add a new constraint check: $ARGUMENTS

Follow `docs/06-simulation-and-checks.md` §3 and §8:
1. Add a YAML entry to `config/checks.yaml`: id, name, type (structural|simulation|claim), severity, skill (it must exist in `apps/api/app/mastery/skills.yaml`, or add it there), a template message, `suppresses`, and priority.
2. Create `apps/api/app/sim/checks/<id_lower>.py` with a pure function `(netlist, components, sim) -> list[Violation]`. Put every number the message needs into `evidence`.
3. Tests: at least 2 positive and 2 negative golden decks in `tests/sim/checks/`. Verify the known-good golden set still produces zero violations.
4. Run the dev benchmark (`uv run python -m eval.run --split dev --system full`) and report this check's false-positive count.
5. Update the check table in `docs/06-simulation-and-checks.md`.
