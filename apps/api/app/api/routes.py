"""REST + SSE API, prefix /v1 (docs/09 §3)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.api.service import Service, new_id
from app.perception.netlist import PerceptionError
from app.perception.preprocess import strip_exif_jpeg
from app.schemas import AnalysisResult, SimResult
from app.sim import simulate
from app.sim.edits import Edit, EditError, apply_edit, delta
from app.sim.spice import ngspice_bin

MAX_UPLOAD = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/heic", "image/heif", "image/webp"}
TERMINAL = {"complete", "needs_retake", "abstained", "error", "needs_confirmation"}

router = APIRouter(prefix="/v1")


def svc(request: Request) -> Service:
    return request.app.state.service  # type: ignore[no-any-return]


def limit_uploads(request: Request) -> None:
    request.app.state.upload_limit(request)


def limit_tutor(request: Request) -> None:
    request.app.state.tutor_limit(request)


class SessionIn(BaseModel):
    student_id: str = Field(pattern=r"^stu_[A-Za-z0-9]{1,40}$")
    assignment_id: str | None = None


class ConfirmIn(BaseModel):
    answers: dict[str, str]


class TutorIn(BaseModel):
    text: str = Field(default="", max_length=2000)


class TutorOut(BaseModel):
    reply: str
    hint_level: int
    violation_id: str | None
    done: bool


class CounterfactualIn(BaseModel):
    op: Literal["flip", "remove", "set_value", "toggle_switch"]
    component: str
    value: float | None = None


class CounterfactualOut(BaseModel):
    before: SimResult
    after: SimResult
    delta: dict[str, dict[str, float]]


@router.get("/healthz")
def healthz() -> dict[str, Any]:
    return {"ok": True, "ngspice": ngspice_bin() is not None}


@router.post("/sessions")
def create_session(body: SessionIn, request: Request) -> dict[str, str]:
    return {"session_id": svc(request).create_session(body.student_id, body.assignment_id)}


@router.post(
    "/sessions/{session_id}/submissions",
    status_code=202,
    dependencies=[Depends(limit_uploads)],
)
async def create_submission(
    session_id: str,
    request: Request,
    background: BackgroundTasks,
    image: UploadFile = File(...),
    claims: str = Form("[]"),
    labels: str = Form("{}"),
    parent_submission_id: str | None = Form(None),
) -> dict[str, str]:
    s = svc(request)
    student = s.session_student(session_id)
    if student is None:
        raise HTTPException(404, "unknown session")
    if parent_submission_id and not s.parent_ok(session_id, parent_submission_id):
        raise HTTPException(
            422, "parent_submission_id must be an earlier submission in this session"
        )
    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "upload a JPEG, PNG or HEIC photo")
    data = await image.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "image larger than 10 MB")
    try:
        claims_list = [str(c) for c in json.loads(claims)][:10]
        labels_map = {str(k): str(v) for k, v in dict(json.loads(labels)).items()}
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, "claims must be a JSON array, labels a JSON object") from exc
    try:
        clean = strip_exif_jpeg(data)  # EXIF stripped, re-encoded (docs/16)
    except PerceptionError as exc:
        raise HTTPException(422, "could not read the image") from exc

    sub_id = new_id("sub")
    uri = s.store.save(sub_id, "original.jpg", clean)
    s.create_submission(session_id, uri, claims_list, parent_submission_id, sub_id)
    background.add_task(
        s.run,
        {
            "submission_id": sub_id,
            "student_id": student,
            "image_uri": uri,
            "claims_raw": claims_list,
            "labels": labels_map,
        },
    )
    return {"submission_id": sub_id}


@router.get("/submissions/{sub_id}")
def get_submission(sub_id: str, request: Request) -> AnalysisResult:
    res = svc(request).result(sub_id)
    if res is None:
        raise HTTPException(404, "unknown submission")
    return res


@router.get("/submissions/{sub_id}/image")
def submission_image(sub_id: str, request: Request, kind: Literal["warped", "original"] = "warped"):  # type: ignore[no-untyped-def]
    """The (EXIF-stripped) photo or the warped page the overlay coordinates refer to."""
    s = svc(request)
    res = s.result(sub_id)
    if res is None:
        raise HTTPException(404, "unknown submission")
    uri = res.warped_uri if kind == "warped" else res.image_uri
    if not uri:
        raise HTTPException(404, f"no {kind} image yet")
    try:
        data = s.store.read(uri)
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "image not available") from exc
    return Response(
        data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"}
    )


@router.get("/submissions/{sub_id}/events")
async def events(sub_id: str, request: Request) -> EventSourceResponse:
    s = svc(request)

    async def gen():  # type: ignore[no-untyped-def]
        sent = 0
        for _ in range(1200):  # ~6 min cap
            values, interrupts = await asyncio.to_thread(s.snapshot, sub_id)
            evs = values.get("events", []) if values else []
            for ev in evs[sent:]:
                yield {"event": ev.get("event", "node_finished"), "data": json.dumps(ev)}
            sent = len(evs)
            if interrupts:
                yield {
                    "event": "confirmation_required",
                    "data": json.dumps(interrupts[0].value, default=str),
                }
                return
            if values and values.get("status") in TERMINAL - {"needs_confirmation"}:
                return
            if await request.is_disconnected():
                return
            await asyncio.sleep(0.3)
        yield {"event": "error", "data": json.dumps({"reason": "timeout"})}

    return EventSourceResponse(gen())


@router.post("/submissions/{sub_id}/confirmations")
def confirm(
    sub_id: str, body: ConfirmIn, request: Request, background: BackgroundTasks
) -> dict[str, bool]:
    s = svc(request)
    _, interrupts = s.snapshot(sub_id)
    if not interrupts:
        raise HTTPException(409, "this submission is not waiting for confirmation")
    background.add_task(s.resume, sub_id, body.answers)
    return {"resumed": True}


@router.post("/submissions/{sub_id}/tutor", dependencies=[Depends(limit_tutor)])
def tutor_turn(sub_id: str, body: TutorIn, request: Request) -> TutorOut:
    """Empty text opens the conversation; each reply returns the next hint (docs/07 §3)."""
    reply = svc(request).tutor_turn(sub_id, body.text.strip() or None)
    if reply is None:
        raise HTTPException(409, "the tutor starts once the analysis is complete")
    return TutorOut(
        reply=reply.text,
        hint_level=reply.hint_level,
        violation_id=reply.violation_id,
        done=reply.done,
    )


@router.post("/submissions/{sub_id}/counterfactual")
def counterfactual(sub_id: str, body: CounterfactualIn, request: Request) -> CounterfactualOut:
    res = svc(request).result(sub_id)
    if res is None or res.netlist is None:
        raise HTTPException(404, "no netlist for this submission")
    try:
        edited = apply_edit(res.netlist, Edit(**body.model_dump()))
    except EditError as exc:
        raise HTTPException(422, str(exc)) from exc
    before, after = simulate(res.netlist), simulate(edited)
    return CounterfactualOut(before=before, after=after, delta=delta(before, after))


@router.get("/students/{student_id}/mastery")
def mastery(student_id: str, request: Request) -> dict[str, Any]:
    return {"skills": svc(request).mastery.student_mastery(student_id)}


@router.delete("/students/{student_id}", status_code=204)
def delete_student(student_id: str, request: Request) -> Response:
    """Right to erasure (docs/16). The random id lives only on the student's device."""
    if not svc(request).delete_student(student_id):
        raise HTTPException(404, "unknown student")
    return Response(status_code=204)
