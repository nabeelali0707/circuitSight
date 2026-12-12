# 09 — Data Model and API

## 1. Core Pydantic schemas (`apps/api/app/schemas.py`)
The graph state types are defined in [04-langgraph-orchestration.md](04-langgraph-orchestration.md) (`Component`, `Net`, `Violation`, `Claim`, `SimResult`, `Ambiguity`). These API-facing models wrap them:

```python
class Netlist(BaseModel):
    components: list[Component]
    nets: list[Net]
    ground_net: str | None = "N0"
    version: str = "1"

class AnalysisResult(BaseModel):
    submission_id: str
    status: Literal["complete","needs_retake","needs_confirmation","abstained","error"]
    image_uri: str
    warped_uri: str | None
    overlay: list[dict]            # [{component_id, kind, bbox, conf, polarity}]
    netlist: Netlist | None
    sim: SimResult | None
    violations: list[Violation]
    messages: list[FeedbackMessage]
    abstain_reason: str | None
    ambiguities: list[Ambiguity]   # unresolved (if abstained) or resolved (with answers)
    timings_ms: dict[str, int]     # per node
    cost_usd: float
    versions: dict[str, str]
```

## 2. Database tables (SQLAlchemy 2.0, Alembic migrations)
```sql
-- pseudonymous: no names, emails, or faces stored
CREATE TABLE classes (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, owner_teacher_id TEXT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now());

CREATE TABLE students (
  id TEXT PRIMARY KEY,               -- random, e.g. "stu_7f3a..."
  class_id TEXT REFERENCES classes(id),
  level TEXT CHECK (level IN ('o_level','a_level','fsc','uni')),
  consent_research BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ DEFAULT now());

CREATE TABLE sessions (
  id TEXT PRIMARY KEY, student_id TEXT REFERENCES students(id),
  assignment_id TEXT, created_at TIMESTAMPTZ DEFAULT now());

CREATE TABLE submissions (
  id TEXT PRIMARY KEY, session_id TEXT REFERENCES sessions(id),
  parent_submission_id TEXT REFERENCES submissions(id),   -- redraws
  image_uri TEXT NOT NULL, warped_uri TEXT,
  claims_raw JSONB DEFAULT '[]',
  status TEXT NOT NULL, abstain_reason TEXT,
  netlist JSONB, sim JSONB, versions JSONB, timings_ms JSONB,
  cost_usd NUMERIC(10,5) DEFAULT 0,
  created_at TIMESTAMPTZ DEFAULT now(),
  delete_after TIMESTAMPTZ NOT NULL);                       -- retention

CREATE TABLE violations (
  id TEXT, submission_id TEXT REFERENCES submissions(id),
  check_id TEXT NOT NULL, severity TEXT NOT NULL, skill TEXT NOT NULL,
  components JSONB, nets JSONB, evidence JSONB, source TEXT,
  resolved_in_submission_id TEXT,
  PRIMARY KEY (submission_id, id));

CREATE TABLE confirmations (
  submission_id TEXT REFERENCES submissions(id), ambiguity_id TEXT,
  kind TEXT, answer TEXT, answered_at TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (submission_id, ambiguity_id));

CREATE TABLE tutor_turns (
  id BIGSERIAL PRIMARY KEY, submission_id TEXT REFERENCES submissions(id),
  violation_id TEXT, role TEXT CHECK (role IN ('tutor','student')),
  hint_level SMALLINT, text TEXT, reply_label TEXT,
  created_at TIMESTAMPTZ DEFAULT now());

CREATE TABLE mastery_events (
  id BIGSERIAL PRIMARY KEY, student_id TEXT REFERENCES students(id),
  submission_id TEXT, skill TEXT, outcome TEXT, p_after REAL,
  created_at TIMESTAMPTZ DEFAULT now());

CREATE TABLE eval_runs (
  id TEXT PRIMARY KEY, split TEXT, system TEXT, config JSONB,
  versions JSONB, metrics JSONB, created_at TIMESTAMPTZ DEFAULT now());
```
SQLite in dev: use `JSON` instead of `JSONB` (SQLAlchemy's `JSON` type handles both).

## 3. REST + SSE API (FastAPI, prefix `/v1`)
| Method | Path | Body / params | Returns |
|---|---|---|---|
| POST | `/sessions` | `{student_id, assignment_id?}` | `{session_id}` |
| POST | `/sessions/{id}/submissions` | multipart: `image`, `claims` (JSON array of strings), `parent_submission_id?` | `{submission_id}` (202 Accepted) |
| GET | `/submissions/{sid}` | — | `AnalysisResult` (partial while running) |
| GET | `/submissions/{sid}/events` | SSE | stream of `{event, node, payload}` |
| POST | `/submissions/{sid}/confirmations` | `{answers: {ambiguity_id: option}}` | `{resumed: true}` |
| POST | `/submissions/{sid}/tutor` | `{text}` | `{reply, hint_level, violation_id}` |
| POST | `/submissions/{sid}/counterfactual` | `{op, component, value?}` | `{before, after, delta}` (backs the sliders) |
| GET | `/students/{id}/mastery` | — | mastery per skill |
| GET | `/classes/{id}/summary` | `since?` | heatmap + top violations |
| DELETE | `/students/{id}` | the random id itself, known only to the student's device | 204; erases photos, results, chats and mastery (right to erasure) |
| GET | `/healthz` | — | `{ok, ngspice: bool, model_hash}` |

**SSE event types:** `node_started`, `node_finished`, `confirmation_required`, `analysis_complete`, `error`.

**Auth (v1):** a signed session token per student link (teacher generates class links). Teacher endpoints need a teacher API key. Keep it simple; this is not a security product.

## 4. Artifact storage layout
```
data/{submission_id}/
  original.jpg   warped.png   ink_mask.png   skeleton.png
  detections.json   polarity_votes.json   wires.json   netlist.json
  deck.cir   spice.log   violations.json   messages.json
```
Retention: `delete_after = created_at + 30 days` by default. A nightly job deletes rows and artifacts. Research-consented eval data is copied to `eval/datasets/` **only** if `consent_research = true`.

> **Implementation note (v1, redraws):** a submission created with `parent_submission_id` (which must belong to the same session, else 422) returns `parent_submission_id` and `redraw_diff = {resolved, persisting, new}` in `AnalysisResult`. Each item is `{check_id, components, violation_id}`, matched on check id plus the same components (`llm.tutor.diff_violations`). The diff is filled only when both analyses are `complete`. It drives the "✔ D1 fixed · ⚠ new: …" banner (docs/10). Mastery is recorded per submission as before.

> **Implementation note (v1, migrations):** Alembic lives in `apps/api/migrations` (`alembic.ini` at the repo root; the URL comes from `DATABASE_URL`, never from the ini). `0001` is the initial schema, including `tutor_turns` and `tutor_states`. SQLite dev/test databases still auto-create with `create_all`; any other database is migrated only (`uv run alembic upgrade head`, which also runs at container start). `tests/unit/test_migrations.py` fails if `app/db/models.py` changes without a migration. A dev SQLite file made by `create_all` can be adopted with `uv run alembic stamp head`.
