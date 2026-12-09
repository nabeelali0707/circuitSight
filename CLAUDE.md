# CLAUDE.md — CircuitSight

Project memory for Claude Code. Read this before every task. The detailed specs live in `docs/`. When a spec and this file disagree, this file wins; flag the conflict to the user.

## What we are building
CircuitSight turns a **photo of a hand-drawn circuit schematic** into:
1. detected components (YOLO26n, ONNX Runtime, CPU),
2. a netlist (wire tracing + union-find),
3. a deterministic **simulation** (ngspice batch mode) and **constraint checks**,
4. a comparison against what the student claimed (e.g. "V_out = 3 V"),
5. feedback phrased by an LLM that may **only verbalize violations the checker produced**,
6. a Socratic tutoring loop and a per-skill mastery log, exposed through MCP.

It is a 30-day solo build and must run with **zero GPUs**. Heavy perception may call VLM APIs. Local inference is CPU only.

## Non-negotiable rules (the "truth contract")
1. **Checker is the source of truth.** Feedback text must reference a `Violation.id`. Any LLM output that mentions a mistake without a matching violation is a bug. `verbalizer.validate()` must reject it.
2. **No new numbers from the LLM.** Numeric values in feedback must appear in the violation's `evidence`. Enforce this with the numeric whitelist check in `verbalizer.validate()`.
3. **Abstain over guess.** If perception confidence is below threshold (see `config/thresholds.yaml`), route to the human-in-the-loop confirmation step (`interrupt`) or return `status="needs_retake"`. Never silently pick.
4. **Blame the ink, not the student, when unsure.** Perception ambiguity → "I couldn't read this part" message. It is never a student error.
5. **Pre-registered evaluation is frozen.** Do not edit `eval/preregistration.md` or the test split manifest `eval/splits/test.sha256` after the first test-set run. Use the dev split for tuning.
6. **No secrets in code or logs.** Read keys from env (`.env`, never committed). Never print keys.
7. **Minors' data.** Strip EXIF on upload. Store pseudonymous student IDs only. Never send faces or names to third-party APIs. See `docs/16-risks-ethics-privacy.md`.

## Tech stack (pin versions in `pyproject.toml` / `package.json`; verify latest on install)
- **Backend:** Python 3.12, `uv`, FastAPI, Pydantic v2, LangGraph, LangSmith.
- **Vision:** Ultralytics YOLO26n (training/export), ONNX Runtime (inference), OpenCV, scikit-image, NumPy.
- **Graph/sim:** networkx, ngspice (CLI, batch mode `ngspice -b`) with a pure-Python MNA fallback for DC linear circuits.
- **LLM/VLM:** provider-agnostic client (`app/llm/client.py`). Default: Gemini Flash-class for crop reading, Claude or Gemini for verbalizing and tutoring. All calls use structured (JSON-schema) outputs.
- **MCP:** official Python MCP SDK (`FastMCP`). Servers: `circuit-sim-mcp`, `mastery-log-mcp`.
- **Frontend:** Next.js (App Router) + TypeScript + Tailwind. SVG overlays. Optional `onnxruntime-web` for live in-browser boxes.
- **DB:** SQLite in dev, Postgres (e.g. Supabase) in prod, via SQLAlchemy 2.0 + Alembic.

## Repo map (target)
```
apps/api/            FastAPI app, LangGraph graph, nodes
  app/graph/         state.py, graph.py, nodes/*.py
  app/perception/    preprocess.py, detect.py, polarity.py, wires.py, netlist.py
  app/sim/           spice.py, mna.py, checks/*.py, claims.py
  app/llm/           client.py, verbalizer.py, tutor.py, prompts loader
  app/mastery/       bkt.py, skills.yaml
  app/api/           routes_*.py, sse.py
mcp/circuit_sim/     MCP server wrapping app/sim
mcp/mastery_log/     MCP server wrapping app/mastery + DB
apps/web/            Next.js frontend
eval/                datasets/, splits/, runners/, reports/, preregistration.md
training/            yolo26n data.yaml, train.py, export_onnx.py
prompts/             versioned prompt files (*.md, with front-matter version)
config/              thresholds.yaml, checks.yaml, models.yaml
docs/                specs (this pack)
```

## Commands
```bash
uv sync                                   # install backend deps
uv run pytest -q                          # unit + golden tests
uv run pytest -m e2e                      # end-to-end on fixtures (needs API keys)
uv run python -m eval.run --split dev --system full      # dev benchmark
uv run python -m eval.run --split test --all             # ONLY after preregistration is frozen
uv run uvicorn app.main:app --reload --app-dir apps/api  # API on :8000
uv run python -m mcp.circuit_sim.server                  # MCP server (stdio)
pnpm --dir apps/web dev                                  # frontend on :3000
uv run python training/train.py --cfg training/data.yaml # CPU training (slow, run overnight)
```
If a command does not exist yet, create it as specified in `docs/13-repo-setup-and-conventions.md`.

## How to work in this repo
- **Before coding a module:** read its spec in `docs/` and check `docs/adr/` for decisions already taken. If you need to deviate, write a new ADR with `/new-adr`. Don't silently diverge.
- **Small vertical slices.** Every PR-sized change comes with tests. Perception changes need a golden-fixture test (`tests/golden/`).
- **Determinism:** seed everything (`config/seeds.yaml`). Set temperature to 0 for any LLM call used in evaluation. Cache LLM responses by hash in dev (`.cache/llm/`).
- **Every LLM call is traced** (LangSmith run name = node name) and has a JSON schema.
- **Prompts are files**, not inline strings. Bump the `version` front-matter when you edit one; the eval report records prompt versions.
- **Units:** SI internally (ohms, volts, amps, farads). Parse "4k7", "4.7kΩ", "470R" in `app/sim/values.py`.
- **STATUS.md is the owner's live progress file.** After every piece of work (code, experiment, decision, blocker), update `STATUS.md`: tick the roadmap boxes, move "Right now", the problems table, the decisions log and the update log. Keep it plain-language and accurate; never tick a box that is not done and verified.
- **Style:** ruff + mypy (strict on `app/sim` and `app/perception`). Frontend uses eslint + prettier.

## Definition of done (any task)
- Tests pass (`uv run pytest -q`), types check, lint clean.
- New behaviour is documented in the relevant `docs/` file.
- For pipeline changes: dev-split benchmark re-run and the delta noted in the PR description.

## Current scope (v1)
DC circuits only: resistors, batteries/DC sources, LEDs/diodes, switches, ground, lamps, and capacitors (open in DC). Free-body diagrams, AC analysis, transistors and ICs are **out of scope** for v1 (see `docs/01-product-brief.md`).

## Slash commands available
`/week-plan`, `/implement-module`, `/add-check`, `/run-eval`, `/new-adr`, `/review-truth-contract` (see `.claude/commands/`).
