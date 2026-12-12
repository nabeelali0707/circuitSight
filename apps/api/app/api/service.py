"""Glue between HTTP routes, the analysis graph, the DB and the mastery log."""

from __future__ import annotations

import os
import secrets
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

import structlog
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel
from sqlalchemy import delete, select

from app import schemas
from app.config import REPO_ROOT
from app.db.models import (
    MasteryEvent,
    Student,
    Submission,
    TutorSessionState,
    TutorTurn,
    utcnow,
)
from app.db.models import Session as DbSession
from app.db.session import session_factory
from app.graph.graph import build_analysis_graph, to_result
from app.graph.perceiver import Perceiver
from app.llm import tutor
from app.llm.client import LLMClient, get_client
from app.mastery.bkt import exercised_skills, outcomes_for
from app.mastery.store import MasteryStore
from app.schemas import AnalysisResult, DiffItem, RedrawDiff, Violation
from app.storage import ArtifactStore

log = structlog.get_logger()

# our own models are the only custom types a checkpoint may contain
CHECKPOINT_TYPES = [
    (schemas.__name__, name)
    for name, obj in vars(schemas).items()
    if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == schemas.__name__
]


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


class Service:
    def __init__(
        self,
        store: ArtifactStore | None = None,
        perceiver: Perceiver | None = None,
        llm: LLMClient | None = None,
        checkpoint_path: str | None = None,
        db_url: str | None = None,
    ) -> None:
        self.store = store or ArtifactStore()
        self.sf = session_factory(db_url)
        self.mastery = MasteryStore(self.sf)
        cp = checkpoint_path or str(REPO_ROOT / "data" / "checkpoints.sqlite")
        Path(cp).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(cp, check_same_thread=False)
        self.llm = llm if llm is not None else get_client("strong")
        self.checkpoints = SqliteSaver(
            self._conn, serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
        )
        self.graph = build_analysis_graph(
            self.checkpoints,
            perceiver=perceiver,
            store=self.store,
            llm=self.llm,
        )

    # ------------------------------------------------------------------ sessions
    def create_session(self, student_id: str, assignment_id: str | None) -> str:
        sid = new_id("ses")
        with self.sf() as db, db.begin():
            if db.get(Student, student_id) is None:
                db.add(Student(id=student_id))
                db.flush()
            db.add(DbSession(id=sid, student_id=student_id, assignment_id=assignment_id))
        return sid

    def session_student(self, session_id: str) -> str | None:
        with self.sf() as db:
            s = db.get(DbSession, session_id)
            return s.student_id if s else None

    # ------------------------------------------------------------------ submissions
    def create_submission(
        self, session_id: str, image_uri: str, claims: list[str], parent: str | None, sub_id: str
    ) -> None:
        with self.sf() as db, db.begin():
            db.add(
                Submission(
                    id=sub_id,
                    session_id=session_id,
                    image_uri=image_uri,
                    claims_raw=claims,
                    parent_submission_id=parent,
                    delete_after=utcnow()
                    + timedelta(days=int(os.environ.get("RETENTION_DAYS") or 30)),
                )
            )

    def _cfg(self, sub_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": sub_id}}

    def run(self, inputs: dict[str, Any]) -> None:
        sub_id = inputs["submission_id"]
        try:
            self.graph.invoke(inputs, self._cfg(sub_id))
        except Exception:  # graph bugs must not kill the worker; recorded as status=error
            log.exception("graph_failed", submission_id=sub_id)
            self._set_status(sub_id, "error")
            return
        self._after_run(sub_id)

    def resume(self, sub_id: str, answers: dict[str, str]) -> None:
        try:  # LangGraph ignores an empty resume value, so "all left blank" needs a placeholder
            self.graph.invoke(Command(resume=answers or {"_": ""}), self._cfg(sub_id))
        except Exception:
            log.exception("graph_resume_failed", submission_id=sub_id)
            self._set_status(sub_id, "error")
            return
        self._after_run(sub_id)

    def snapshot(self, sub_id: str) -> tuple[dict[str, Any], list[Any]]:
        st = self.graph.get_state(self._cfg(sub_id))
        interrupts = [i for t in st.tasks for i in t.interrupts]
        return dict(st.values or {}), interrupts

    def result(self, sub_id: str) -> AnalysisResult | None:
        values, interrupts = self.snapshot(sub_id)
        if not values:
            with self.sf() as db:
                row = db.get(Submission, sub_id)
            if row is None:
                return None
            return AnalysisResult(
                submission_id=sub_id,
                status=row.status,  # type: ignore[arg-type]
                image_uri=row.image_uri,
                parent_submission_id=row.parent_submission_id,
            )
        res = to_result(values, interrupts or None)
        return self._with_redraw_diff(res)

    def _with_redraw_diff(self, res: AnalysisResult) -> AnalysisResult:
        with self.sf() as db:
            row = db.get(Submission, res.submission_id)
            parent = (
                db.get(Submission, row.parent_submission_id)
                if row and row.parent_submission_id
                else None
            )
            parent_result = parent.result if parent is not None else None
        if row is None or row.parent_submission_id is None:
            return res
        res.parent_submission_id = row.parent_submission_id
        if (
            res.status != "complete"
            or not parent_result
            or parent_result.get("status") != "complete"
        ):
            return res
        old = [Violation.model_validate(v) for v in parent_result.get("violations", [])]
        d = tutor.diff_violations(old, res.violations)

        def items(vs: list[Violation]) -> list[DiffItem]:
            return [
                DiffItem(check_id=v.check_id, components=v.components, violation_id=v.id)
                for v in vs
            ]

        res.redraw_diff = RedrawDiff(
            resolved=items(d["resolved"]), persisting=items(d["persisting"]), new=items(d["new"])
        )
        return res

    def parent_ok(self, session_id: str, parent_id: str) -> bool:
        with self.sf() as db:
            parent = db.get(Submission, parent_id)
            return parent is not None and parent.session_id == session_id

    def _set_status(self, sub_id: str, status: str, result: dict[str, Any] | None = None) -> None:
        with self.sf() as db, db.begin():
            row = db.get(Submission, sub_id)
            if row is not None:
                row.status = status
                if result is not None:
                    row.result = result

    def _after_run(self, sub_id: str) -> None:
        res = self.result(sub_id)
        if res is None:
            return
        self._set_status(sub_id, res.status, res.model_dump(mode="json"))
        if res.status == "complete" and res.netlist is not None:
            values, _ = self.snapshot(sub_id)
            kinds = {c.kind for c in res.netlist.components}
            violated = {v.skill for v in res.violations if v.severity != "info"}
            outcomes = outcomes_for(
                exercised_skills(kinds, bool(values.get("claims_raw"))), violated
            )
            self.mastery.record_attempt(
                values.get("student_id", "stu_anon"),
                sub_id,
                list(outcomes.items()),
                [v.check_id for v in res.violations],
            )

    # ------------------------------------------------------------------ deletion (docs/16)
    def _delete_submissions(self, ids: list[str]) -> None:
        for sid in ids:
            self.store.delete(sid)
            self.checkpoints.delete_thread(sid)
        with self.sf() as db, db.begin():  # tutor turns and state go with the row (FK cascade)
            db.execute(delete(Submission).where(Submission.id.in_(ids)))

    def purge_expired(self) -> int:
        """Delete photos, results and chats past their retention date."""
        with self.sf() as db:
            ids = list(db.scalars(select(Submission.id).where(Submission.delete_after < utcnow())))
        if ids:
            self._delete_submissions(ids)
            log.info("purged_expired", n=len(ids))
        return len(ids)

    def delete_student(self, student_id: str) -> bool:
        """Erase everything stored for one pseudonymous id."""
        with self.sf() as db:
            if db.get(Student, student_id) is None:
                return False
            ids = list(
                db.scalars(
                    select(Submission.id)
                    .join(DbSession, Submission.session_id == DbSession.id)
                    .where(DbSession.student_id == student_id)
                )
            )
        self._delete_submissions(ids)
        with self.sf() as db, db.begin():
            db.execute(delete(MasteryEvent).where(MasteryEvent.student_id == student_id))
            db.execute(delete(DbSession).where(DbSession.student_id == student_id))
            db.execute(delete(Student).where(Student.id == student_id))
        return True

    # ------------------------------------------------------------------ tutor
    def _student_level(self, sub_id: str) -> str:
        with self.sf() as db:
            sub = db.get(Submission, sub_id)
            ses = db.get(DbSession, sub.session_id) if sub else None
            stu = db.get(Student, ses.student_id) if ses else None
            return stu.level if stu else "a_level"

    def tutor_turn(self, sub_id: str, text: str | None) -> tutor.TutorReply | None:
        """One tutor turn over a completed analysis; None when there is nothing to tutor yet."""
        res = self.result(sub_id)
        if res is None or res.status != "complete":
            return None
        level = self._student_level(sub_id)
        with self.sf() as db, db.begin():
            row = db.get(TutorSessionState, sub_id)
            st = (
                tutor.TutorState.from_json(row.state)
                if row is not None
                else tutor.start(res.violations, level)
            )
            reply = tutor.step(st, res.violations, text or None, self.llm, level)
            if text:
                db.add(
                    TutorTurn(
                        submission_id=sub_id,
                        violation_id=reply.violation_id,
                        role="student",
                        text=text[:2000],
                        reply_label=reply.reply_label,
                    )
                )
            db.add(
                TutorTurn(
                    submission_id=sub_id,
                    violation_id=reply.violation_id,
                    role="tutor",
                    hint_level=reply.hint_level,
                    text=reply.text,
                    source=reply.source,
                )
            )
            if row is None:
                db.add(TutorSessionState(submission_id=sub_id, state=st.to_json()))
            else:
                row.state = st.to_json()
        return reply
