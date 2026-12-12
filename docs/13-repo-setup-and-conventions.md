# 13 — Repo Setup and Conventions

## 1. Directory layout
```
circuitsight/
├── CLAUDE.md
├── README.md
├── .claude/commands/            # slash commands (from this pack)
├── .mcp.json                    # local MCP servers for Claude Code
├── apps/
│   ├── api/
│   │   ├── app/
│   │   │   ├── main.py          # FastAPI app factory
│   │   │   ├── schemas.py
│   │   │   ├── graph/{state.py, graph.py, tutor_graph.py, nodes/}
│   │   │   ├── perception/{preprocess.py, detect.py, polarity.py, wires.py, netlist.py}
│   │   │   ├── sim/{spice.py, mna.py, values.py, claims.py, checks/}
│   │   │   ├── llm/{client.py, verbalizer.py, tutor.py, prompts.py}
│   │   │   ├── mastery/{bkt.py, skills.yaml}
│   │   │   ├── api/{routes_sessions.py, routes_submissions.py, routes_tutor.py, sse.py}
│   │   │   ├── db/{models.py, session.py}
│   │   │   └── run.py           # CLI: analyse one image
│   │   ├── alembic/
│   │   └── Dockerfile
│   └── web/                     # Next.js
├── mcp/{circuit_sim/server.py, mastery_log/server.py}
├── training/{class_map.yaml, convert_cghd.py, data.yaml, train.py, export_onnx.py}
├── eval/{datasets/, splits/, run.py, score.py, baselines/, reports/, preregistration.md}
├── prompts/
├── config/{thresholds.yaml, checks.yaml, components.yaml, models.yaml, seeds.yaml, calibration.json}
├── tests/{unit/, golden/, sim/, e2e/, mcp/}
├── models/                      # ONNX weights (git-lfs or downloaded by script)
├── docs/                        # this pack
├── pyproject.toml   uv.lock   .env.example   .pre-commit-config.yaml
└── .github/workflows/ci.yml
```

## 2. Python dependencies (`pyproject.toml`; versions to pin at install time)
```
fastapi, uvicorn[standard], pydantic>=2, pydantic-settings, sse-starlette,
langgraph, langgraph-checkpoint-sqlite, langgraph-checkpoint-postgres, langsmith,
mcp,                                  # official MCP Python SDK
anthropic, google-genai, openai,      # provider adapters (use what you have keys for)
onnxruntime, opencv-python-headless, scikit-image, numpy, scipy, networkx, pillow, pillow-heif,
sqlalchemy>=2, alembic, psycopg[binary],
pyyaml, tenacity, structlog, python-multipart
[dev] pytest, pytest-asyncio, hypothesis, ruff, mypy, pre-commit, respx
[train] ultralytics                    # only in the training env (AGPL; see ADR-0002)
```
System packages: `ngspice` (`apt-get install -y ngspice`; on macOS `brew install ngspice`; on Windows use the binary distribution or run the API through WSL/Docker).

## 3. Environment variables (`.env.example`)
```
APP_ENV=dev
DATABASE_URL=sqlite:///data/dev.db
ARTIFACT_DIR=./data
DETECTOR_ONNX=./models/yolo26n_circuits.onnx
LLM_PROVIDER_FAST=google          # crop reads
LLM_MODEL_FAST=                   # empty: gemini-3.5-flash-lite (applies only with LLM_PROVIDER_FAST set)
LLM_PROVIDER_STRONG=anthropic     # verbalizer/tutor
LLM_MODEL_STRONG=                 # fill with current model id
GOOGLE_API_KEY=
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=circuitsight-dev
LANGSMITH_HIDE_INPUTS=false       # set true in prod if images/claims must not leave
RETENTION_DAYS=30
```
Never commit `.env`. `.claude/settings.json` in this pack denies Claude Code from reading it.

## 4. Conventions
- **IDs:** prefix-typed random strings (`sub_`, `ses_`, `stu_`). Component IDs follow SPICE letters: `R1` resistor, `D1` diode/LED, `V1` source/battery, `S1` switch, `C1` capacitor, `LMP1` lamp. Keep `L` for inductors.
- **Units:** SI floats internally; format for display only in the frontend/verbalizer.
- **Coordinates:** pixels in the *warped* image space; store the homography to map back to the original.
- **Errors:** raise domain exceptions (`PerceptionError`, `SimulationError`), and convert them to graph states, never 500s.
- **Logging:** `structlog` JSON. Never log image bytes or API keys.
- **Config over constants:** every threshold lives in `config/*.yaml`, loaded once and recorded in `versions`.
- **Branching:** `main` is always demoable. Use short feature branches with conventional commits (`feat:`, `fix:`, `eval:`, `docs:`).

## 5. CI (`.github/workflows/ci.yml`)
1. `uv sync --frozen`
2. `ruff check` + `ruff format --check` + `mypy apps/api/app/sim apps/api/app/perception`
3. `apt-get install ngspice` → `pytest -q -m "not e2e"` (golden + sim + unit + mcp)
4. Frontend: `pnpm lint && pnpm build`
5. Nightly (optional): `pytest -m e2e` with cached LLM responses

## 6. Docker (API)
```dockerfile
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ngspice libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY apps/api ./apps/api
COPY config ./config
COPY prompts ./prompts
COPY models ./models
ENV PYTHONPATH=/srv/apps/api
CMD ["uv","run","uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
```
(`libgl1` may be unnecessary with `opencv-python-headless`; remove it if the build is clean without it.)

## 7. Working with Claude Code on this repo
- Start each session with: "Read CLAUDE.md and docs/12-roadmap-30-days.md; today is Day N." Then use `/week-plan`.
- For each module: `/implement-module <module path>`. It reads the spec, writes tests first, implements, and runs the tests.
- Before merging anything that touches the LLM layer: `/review-truth-contract`.
- Keep `.mcp.json` pointing at the local MCP servers so Claude Code itself can call `check_circuit` while debugging checks.
