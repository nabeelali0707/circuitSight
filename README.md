# CircuitSight — Project Documentation Pack

> **One-liner:** Photograph a hand-drawn circuit. CircuitSight detects every component, rebuilds the circuit's connections (its netlist), **simulates the student's own drawing**, and points to the exact physics mistake. It explains the mistake only from checks a real simulator ran, never from an LLM's guess.

This pack is written to be dropped into the root of an empty repo and used with **Claude Code**. `CLAUDE.md` is the project memory Claude Code loads automatically. Everything under `docs/` is the build specification.

## Developer quick start
Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you), and optionally `ngspice` on `PATH` (without it the pure-Python MNA solver is used for DC linear circuits). No GPU and no API keys are needed for the test suite.

```bash
uv sync                                    # install backend + dev deps
cp .env.example .env                       # then fill only the keys you have (never commit .env)
uv run pytest -q                           # unit + golden + sim + MCP tests (no network)
uv run ruff check . && uv run mypy apps/api/app/sim apps/api/app/perception
uv run uvicorn app.main:app --reload --app-dir apps/api      # API on :8000 (/v1/healthz)
uv run python -m mcp_servers.circuit_sim.server              # MCP server over stdio (ADR-0007)
uv run alembic upgrade head                                  # DB schema for Postgres (SQLite dev auto-creates)
uv run alembic revision --autogenerate -m "<change>"         # after editing app/db/models.py
uv run python -m eval.run --split variants --system oracle-netlist   # eval sanity run
docker build -f apps/api/Dockerfile -t circuitsight-api .    # API image with ngspice
```

Detector training (ADR-0010; the public CGHD dataset only, never student or eval photos):

```bash
uv run python training/convert_cghd.py --src <unzipped CGHD folder>   # -> data/cghd_yolo.zip + SHA-256
git archive -o data/circuitsight_training_code.zip HEAD training config/seeds.yaml
# upload both zips to Drive/circuitsight-training, open training/colab_train.ipynb on a T4, run cells in order
uv run python training/verify_onnx.py --onnx models/yolo26n_circuits.onnx --reference <onnx_predictions.json>
uv sync --group train && uv run python training/train.py --cfg training/data.yaml --device cpu   # CPU fallback (slow)
```

What runs today: preprocessing, wire tracing, geometry + VLM polarity votes, VLM value/switch readers, netlist building, simulation (ngspice or MNA), checks C01–C10 and claim checks K01–K03, the truth-contract validator with template fallback, the LangGraph analysis graph with human-in-the-loop questions, the Socratic tutor, redraw diffs, the REST/SSE API, mastery logging, both MCP servers, the eval harness, the detector training scripts (ADR-0010) and the web frontend (`apps/web`, see its README). The trained detector (`models/yolo26n_circuits.onnx`) is not in git; without it photo uploads abstain with "detector model not installed", and `scripts/dev_stub_api.py` gives the UI a canned result. Not yet: the teacher dashboard and in-browser live boxes. Deployment: [docs/deploy.md](docs/deploy.md). Progress is logged in [docs/devlog.md](docs/devlog.md).

## Who this is for
- **You (solo builder):** a 30-day build plan, zero-GPU, that doubles as an FYP and a startup MVP.
- **Claude Code:** project rules, commands, architecture, and acceptance criteria, so it can implement the system module by module.
- **FYP committee / investors:** the problem, the research foundation, the hypotheses and the evaluation protocol.

## Read in this order
| # | File | What it covers |
|---|------|----------------|
| 0 | [CLAUDE.md](CLAUDE.md) | Rules and context Claude Code must follow on every task |
| 1 | [docs/01-product-brief.md](docs/01-product-brief.md) | Problem, users, scope, non-goals |
| 2 | [docs/02-research-foundation.md](docs/02-research-foundation.md) | Papers, datasets, the gap we exploit, hypotheses |
| 3 | [docs/03-system-architecture.md](docs/03-system-architecture.md) | End-to-end architecture, components, data flow, deployment |
| 4 | [docs/04-langgraph-orchestration.md](docs/04-langgraph-orchestration.md) | State schema, nodes, edges, human-in-the-loop interrupts, loops |
| 5 | [docs/05-perception-pipeline.md](docs/05-perception-pipeline.md) | Image preprocessing, YOLO26n detection, polarity, wire tracing, netlist |
| 6 | [docs/06-simulation-and-checks.md](docs/06-simulation-and-checks.md) | ngspice simulation, constraint-check catalogue, claim comparison |
| 7 | [docs/07-llm-layer-and-tutoring.md](docs/07-llm-layer-and-tutoring.md) | Constrained verbalizer, Socratic hint policy, mastery tracking |
| 8 | [docs/08-mcp-servers.md](docs/08-mcp-servers.md) | Custom MCP servers and tool contracts |
| 9 | [docs/09-data-model-and-api.md](docs/09-data-model-and-api.md) | Pydantic models, database tables, REST/SSE API |
| 10 | [docs/10-frontend-ux.md](docs/10-frontend-ux.md) | Screens, interactions, live overlay, teacher dashboard |
| 11 | [docs/11-evaluation-protocol.md](docs/11-evaluation-protocol.md) | Datasets, baselines, metrics, pre-registered thresholds, ablations |
| 12 | [docs/12-roadmap-30-days.md](docs/12-roadmap-30-days.md) | Day-by-day plan with go/no-go gates |
| 13 | [docs/13-repo-setup-and-conventions.md](docs/13-repo-setup-and-conventions.md) | Repo layout, tooling, environment variables, CI, coding standards |
| 14 | [docs/14-testing-strategy.md](docs/14-testing-strategy.md) | Unit, golden, property and end-to-end tests |
| 15 | [docs/15-observability-and-cost.md](docs/15-observability-and-cost.md) | LangSmith tracing, metrics, cost/latency budgets |
| 16 | [docs/16-risks-ethics-privacy.md](docs/16-risks-ethics-privacy.md) | Risk register, consent, minors' data, safety rules |
| 17 | [docs/17-startup-and-gtm.md](docs/17-startup-and-gtm.md) | Buyers, wedge, pricing hypotheses, first 10 users, moat |
| 18 | [docs/18-demo-script.md](docs/18-demo-script.md) | 30-second and 3-minute demo scripts |
| 19 | [docs/19-fyp-thesis-outline.md](docs/19-fyp-thesis-outline.md) | Chapter-by-chapter thesis outline |
| 20 | [docs/20-glossary-and-open-questions.md](docs/20-glossary-and-open-questions.md) | Terms, open questions, Day-1 verification checklist |
| — | [docs/adr/](docs/adr/) | Architecture Decision Records (why each big choice was made) |
| — | [prompts/](prompts/) | Versioned LLM prompts (transcription, polarity, verbalizer, tutor) |
| — | [.claude/commands/](.claude/commands/) | Claude Code slash commands for recurring workflows |

## The core idea in one diagram
```
photo ──► preprocess ──► YOLO26n detect ──► polarity (VLM crop, voted) ──► wire trace ──► NETLIST
                                                                                         │
       student claims ("V_out = 3 V")                                                    ▼
                │                                               ngspice simulate + constraint checks
                └──────────────────────────────► claim compare ◄─────────┘
                                                      │  (list of Violations — the ONLY source of truth)
                                                      ▼
                                   constrained LLM verbalizer ──► Socratic tutor loop ──► mastery log (MCP)
```
**The design rule everything follows:** the LLM may *describe* a violation that the deterministic checker found. It may never *invent* one. When perception isn't confident, the system **asks or abstains**. It does not guess.

## Status of facts in this pack
Research figures come from the Stage-1 research report in this conversation, which cites arXiv preprints and other sources. Several anchors are 2026 **preprints**. Treat their headline numbers as single-study results, and re-verify them on Day 1 ([checklist](docs/20-glossary-and-open-questions.md#day-1-verification-checklist)). Thresholds, budgets and pricing are **design targets or hypotheses**, labelled as such. They are not measured results.
