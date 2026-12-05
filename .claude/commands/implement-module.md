---
description: Implement one module from its spec, tests first
argument-hint: <module path, e.g. apps/api/app/perception/wires.py>
---
Implement `$ARGUMENTS` for CircuitSight.

1. Find the governing spec in `docs/` (perception → 05, sim → 06, llm → 07, mcp → 08, api/db → 09, graph → 04) and any relevant ADRs in `docs/adr/`. Quote the requirements you're implementing.
2. Write tests first (unit + golden/property where the testing strategy in `docs/14-testing-strategy.md` requires them). Run them and show that they fail.
3. Implement the module so that it uses typed Pydantic models from `schemas.py`, reads every threshold from `config/*.yaml`, and raises domain exceptions, never bare excepts.
4. Run `uv run pytest -q`, `ruff check`, and `mypy` on the module. Fix everything.
5. If you had to deviate from the spec, stop and propose an ADR (`/new-adr`) instead of silently changing behaviour.
6. Update the spec doc if the behaviour was clarified. Summarize what changed and what's left.
