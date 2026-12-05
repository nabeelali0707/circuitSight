"""mastery-log MCP server: the integration point for schools (docs/08 §2).

Append-only; no delete tool (deletions go through the admin API).
Run: uv run python -m mcp_servers.mastery_log.server
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from app.db.session import session_factory
from app.mastery.store import MasteryStore
from app.storage import ArtifactStore
from mcp.server import MCPServer
from pydantic import BaseModel

import mcp_servers  # noqa: F401  (path setup)

mcp = MCPServer("mastery-log")


class SkillOutcome(BaseModel):
    skill: str
    outcome: Literal["correct", "incorrect", "partial"]


def _store() -> MasteryStore:
    return MasteryStore(session_factory())


@mcp.tool()
def record_attempt(
    student_id: str,
    submission_id: str,
    skills: list[SkillOutcome],
    violations: list[str] | None = None,
) -> dict[str, Any]:
    """Append one attempt (per-skill outcomes) and return updated BKT mastery."""
    m = _store().record_attempt(
        student_id, submission_id, [(s.skill, s.outcome) for s in skills], violations or []
    )
    return {"mastery": m}


@mcp.tool()
def get_student_mastery(student_id: str) -> dict[str, Any]:
    """Mastery per skill for one (pseudonymous) student."""
    return {"skills": _store().student_mastery(student_id)}


@mcp.tool()
def get_class_summary(class_id: str, since: str | None = None) -> dict[str, Any]:
    """Aggregated class summary: top violations, skill heatmap, n_students (no per-student PII)."""
    return _store().class_summary(class_id, datetime.fromisoformat(since) if since else None)


@mcp.tool()
def export_csv(class_id: str, since: str | None = None) -> dict[str, str]:
    """Write a teacher CSV (skill, mean mastery) and return its URI."""
    text = _store().export_csv(class_id, datetime.fromisoformat(since) if since else None)
    uri = ArtifactStore().save("exports", f"class_{class_id}.csv", text)
    return {"uri": uri}


if __name__ == "__main__":
    mcp.run()
