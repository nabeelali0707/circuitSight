"""Mastery log backed by the DB: append-only events + BKT state derived from them (docs/08 §2)."""

from __future__ import annotations

import csv
import io
from collections import Counter
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.db.models import MasteryEvent, Student
from app.mastery.bkt import Outcome, params, update


class MasteryStore:
    def __init__(self, sf: sessionmaker) -> None:  # type: ignore[type-arg]
        self.sf = sf

    def _current(self, db: Any, student_id: str, skill: str) -> float:
        row = db.scalars(
            select(MasteryEvent)
            .where(MasteryEvent.student_id == student_id, MasteryEvent.skill == skill)
            .order_by(MasteryEvent.id.desc())
            .limit(1)
        ).first()
        return row.p_after if row else params(skill).p_init

    def record_attempt(
        self,
        student_id: str,
        submission_id: str | None,
        skills: list[tuple[str, Outcome]],
        violations: list[str],
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        with self.sf() as db, db.begin():
            if db.get(Student, student_id) is None:
                db.add(Student(id=student_id))
                db.flush()
            for skill, outcome in skills:
                p = update(self._current(db, student_id, skill), outcome, params(skill))
                db.add(
                    MasteryEvent(
                        student_id=student_id,
                        submission_id=submission_id,
                        skill=skill,
                        outcome=outcome,
                        p_after=p,
                        violations=violations,
                    )
                )
                out[skill] = round(p, 4)
        return out

    def student_mastery(self, student_id: str) -> dict[str, dict[str, Any]]:
        with self.sf() as db:
            rows = db.scalars(
                select(MasteryEvent)
                .where(MasteryEvent.student_id == student_id)
                .order_by(MasteryEvent.id)
            ).all()
        res: dict[str, dict[str, Any]] = {}
        for r in rows:
            e = res.setdefault(r.skill, {"p": 0.0, "n_attempts": 0, "last_seen": None})
            e["p"] = round(r.p_after, 4)
            e["n_attempts"] += 1
            e["last_seen"] = r.created_at.isoformat()
        return res

    def class_summary(self, class_id: str, since: datetime | None = None) -> dict[str, Any]:
        """Aggregated only: no per-student rows leave this function."""
        with self.sf() as db:
            q = (
                select(MasteryEvent, Student.id)
                .join(Student, Student.id == MasteryEvent.student_id)
                .where(Student.class_id == class_id)
            )
            if since is not None:
                q = q.where(MasteryEvent.created_at >= since)
            rows = db.execute(q).all()
        viol: Counter[str] = Counter()
        latest: dict[tuple[str, str], float] = {}
        students: set[str] = set()
        for ev, sid in rows:
            students.add(sid)
            latest[(sid, ev.skill)] = ev.p_after
            if ev.outcome == "incorrect":
                viol.update(ev.violations)
        heat: dict[str, list[float]] = {}
        for (_, skill), p in latest.items():
            heat.setdefault(skill, []).append(p)
        return {
            "n_students": len(students),
            "top_violations": [{"check_id": k, "count": n} for k, n in viol.most_common(5)],
            "skill_heatmap": {k: round(sum(v) / len(v), 4) for k, v in sorted(heat.items())},
        }

    def export_csv(self, class_id: str, since: datetime | None = None) -> str:
        s = self.class_summary(class_id, since)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["skill", "mean_mastery"])
        for k, v in s["skill_heatmap"].items():
            w.writerow([k, v])
        return buf.getvalue()
