"""API contract tests: upload limits, EXIF stripping, async run, HITL resume, SSE, mastery."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from app.api.service import Service
from app.main import create_app
from app.schemas import Ambiguity
from app.storage import ArtifactStore
from fastapi.testclient import TestClient
from PIL import Image

from tests.unit.test_graph import StubPerceiver, _photo, led_circuit


@pytest.fixture(autouse=True)
def _mna(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NGSPICE_BIN", "no-ngspice-here")


def make_client(tmp_path, perceiver) -> TestClient:
    from app.db import session as dbs

    dbs.get_engine.cache_clear()
    service = Service(
        store=ArtifactStore(tmp_path / "art"),
        perceiver=perceiver,
        llm=None,
        checkpoint_path=str(tmp_path / "cp.sqlite"),
        db_url=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
    )
    service.graph  # noqa: B018
    return TestClient(create_app(service=service))


def _session(client: TestClient) -> str:
    r = client.post("/v1/sessions", json={"student_id": "stu_abc123"})
    assert r.status_code == 200
    return r.json()["session_id"]


def _upload(client, ses, data: bytes, ctype="image/png", claims=None):
    return client.post(
        f"/v1/sessions/{ses}/submissions",
        files={"image": ("x.png", data, ctype)},
        data={"claims": json.dumps(claims or [])},
    )


def test_health_and_session_validation(tmp_path) -> None:
    with make_client(tmp_path, StubPerceiver(led_circuit(False))) as c:
        assert c.get("/v1/healthz").json()["ok"] is True
        assert c.post("/v1/sessions", json={"student_id": "Ali Khan"}).status_code == 422


def test_full_flow_and_mastery(tmp_path) -> None:
    with make_client(tmp_path, StubPerceiver(led_circuit(True))) as c:
        ses = _session(c)
        r = _upload(c, ses, _photo(), claims=["LED is on"])
        assert r.status_code == 202
        sid = r.json()["submission_id"]
        res = c.get(f"/v1/submissions/{sid}").json()  # background task ran
        assert res["status"] == "complete"
        assert "C04_LED_REVERSED" in {v["check_id"] for v in res["violations"]}

        cf = c.post(
            f"/v1/submissions/{sid}/counterfactual", json={"op": "flip", "component": "D1"}
        ).json()
        assert cf["after"]["branch_i"]["D1"] > 0.01

        with c.stream("GET", f"/v1/submissions/{sid}/events") as stream:
            body = "".join(stream.iter_text())
        assert "node_finished" in body and "analysis_complete" in body

        m = c.get("/v1/students/stu_abc123/mastery").json()["skills"]
        assert m["diode_polarity"]["n_attempts"] == 1


def test_upload_limits(tmp_path) -> None:
    with make_client(tmp_path, StubPerceiver(led_circuit(False))) as c:
        ses = _session(c)
        assert _upload(c, ses, b"hello", ctype="text/plain").status_code == 415
        assert _upload(c, ses, b"\x00" * (10 * 1024 * 1024 + 5)).status_code == 413
        assert _upload(c, ses, b"not really a png").status_code == 422
        assert (
            c.post(
                "/v1/sessions/ses_nope/submissions",
                files={"image": ("x.png", _photo(), "image/png")},
            ).status_code
            == 404
        )


def test_exif_stripped_on_disk(tmp_path) -> None:
    img = Image.fromarray(np.full((900, 1200, 3), 230, np.uint8))
    exif = Image.Exif()
    exif[0x010F] = "SecretPhoneMaker"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    with make_client(tmp_path, StubPerceiver(led_circuit(False))) as c:
        ses = _session(c)
        sid = _upload(c, ses, buf.getvalue(), ctype="image/jpeg").json()["submission_id"]
    stored = (tmp_path / "art" / sid / "original.jpg").read_bytes()
    assert b"SecretPhoneMaker" not in stored


def test_hitl_over_api(tmp_path) -> None:
    po = led_circuit(True)
    po.ambiguities = [
        Ambiguity(
            id="A1",
            kind="polarity",
            region=(0, 0, 1, 1),
            question="Which way does D1 point?",
            options=["as_detected", "reversed"],
            impact=1.0,
            component="D1",
        )
    ]
    with make_client(tmp_path, StubPerceiver(po)) as c:
        ses = _session(c)
        sid = _upload(c, ses, _photo()).json()["submission_id"]
        res = c.get(f"/v1/submissions/{sid}").json()
        assert res["status"] == "needs_confirmation"
        with c.stream("GET", f"/v1/submissions/{sid}/events") as stream:
            assert "confirmation_required" in "".join(stream.iter_text())
        assert c.post(
            f"/v1/submissions/{sid}/confirmations", json={"answers": {"A1": "reversed"}}
        ).json() == {"resumed": True}
        res = c.get(f"/v1/submissions/{sid}").json()
        assert res["status"] == "complete"
        assert (
            c.post(
                f"/v1/submissions/{sid}/confirmations", json={"answers": {"A1": "reversed"}}
            ).status_code
            == 409
        )


def test_tutor_over_api(tmp_path) -> None:
    with make_client(tmp_path, StubPerceiver(led_circuit(True))) as c:
        ses = _session(c)
        sid = _upload(c, ses, _photo()).json()["submission_id"]
        first = c.post(f"/v1/submissions/{sid}/tutor", json={"text": ""}).json()
        assert first["hint_level"] == 1 and first["violation_id"] and not first["done"]
        nxt = c.post(f"/v1/submissions/{sid}/tutor", json={"text": "just tell me"}).json()
        assert nxt["hint_level"] == 3 and nxt["violation_id"] == first["violation_id"]
        assert c.post("/v1/submissions/sub_nope/tutor", json={"text": ""}).status_code == 409

        from app.db.models import TutorTurn
        from sqlalchemy import select

        svc = c.app.state.service
        with svc.sf() as db:
            roles = [t.role for t in db.scalars(select(TutorTurn).order_by(TutorTurn.id))]
        assert roles == ["tutor", "student", "tutor"]


def test_redraw_diff(tmp_path) -> None:
    perceiver = StubPerceiver(led_circuit(True))
    with make_client(tmp_path, perceiver) as c:
        ses = _session(c)
        first = _upload(c, ses, _photo()).json()["submission_id"]
        perceiver.out = led_circuit(False)  # student fixed the LED
        r = c.post(
            f"/v1/sessions/{ses}/submissions",
            files={"image": ("x.png", _photo(), "image/png")},
            data={"claims": "[]", "parent_submission_id": first},
        )
        second = r.json()["submission_id"]
        res = c.get(f"/v1/submissions/{second}").json()
        assert res["parent_submission_id"] == first
        diff = res["redraw_diff"]
        assert [d["check_id"] for d in diff["resolved"]] == ["C04_LED_REVERSED"]
        assert [d["check_id"] for d in diff["persisting"]] == ["C02_NO_GROUND_SYMBOL"]
        assert diff["new"] == []

        other = _session(c)
        bad = c.post(
            f"/v1/sessions/{other}/submissions",
            files={"image": ("x.png", _photo(), "image/png")},
            data={"parent_submission_id": first},
        )
        assert bad.status_code == 422


def test_warped_image_endpoint(tmp_path) -> None:
    with make_client(tmp_path, StubPerceiver(led_circuit(False))) as c:
        ses = _session(c)
        sid = _upload(c, ses, _photo()).json()["submission_id"]
        r = c.get(f"/v1/submissions/{sid}/image")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        assert r.content[:2] == b"\xff\xd8"
        assert c.get(f"/v1/submissions/{sid}/image?kind=original").status_code == 200
        assert c.get("/v1/submissions/sub_nope/image").status_code == 404
        assert c.get(f"/v1/submissions/{sid}/image?kind=../etc").status_code == 422
        with c.stream("GET", f"/v1/submissions/{sid}/events") as stream:
            body = "".join(stream.iter_text())
        assert '"size": [' in body  # quality_gate reports the warped size for the overlay


def test_delete_student_and_retention(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    with make_client(tmp_path, StubPerceiver(led_circuit(True))) as c:
        svc = c.app.state.service
        sid = _upload(c, _session(c), _photo()).json()["submission_id"]
        c.post(f"/v1/submissions/{sid}/tutor", json={"text": ""})
        assert svc.purge_expired() == 0 and (tmp_path / "art" / sid).exists()
        assert c.delete("/v1/students/stu_abc123").status_code == 204
        assert c.get(f"/v1/submissions/{sid}").status_code == 404
        assert not (tmp_path / "art" / sid).exists()
        assert c.delete("/v1/students/stu_abc123").status_code == 404

        monkeypatch.setenv("RETENTION_DAYS", "-1")
        old = _upload(c, _session(c), _photo()).json()["submission_id"]
        assert svc.purge_expired() == 1
        assert c.get(f"/v1/submissions/{old}").status_code == 404


def test_upload_rate_limit(tmp_path) -> None:
    from app.api.limits import RateLimit

    with make_client(tmp_path, StubPerceiver(led_circuit(False))) as c:
        c.app.state.upload_limit = RateLimit(per_client=1, total=10, window_s=60)
        ses = _session(c)
        assert _upload(c, ses, _photo()).status_code == 202
        assert _upload(c, ses, _photo()).status_code == 429
    lim = RateLimit(per_client=2, total=3, window_s=10)
    assert [lim.allow(k, 0.0) for k in ("a", "a", "a", "b", "c")] == [
        True,
        True,
        False,
        True,
        False,
    ]
    assert lim.allow("a", 11.0)


def test_checkpoints_accept_only_our_types(tmp_path, caplog) -> None:
    with make_client(tmp_path, StubPerceiver(led_circuit(True))) as c:
        sid = _upload(c, _session(c), _photo()).json()["submission_id"]
        assert c.get(f"/v1/submissions/{sid}").json()["netlist"]["components"]
    assert "unregistered type" not in caplog.text
