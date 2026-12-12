"""C2: a real photo through the real API (detector, tracer, graph, checker, feedback, tutor).

Needs the local detector model and the CGHD photos (both git-ignored); skipped otherwise.

    uv run pytest -m e2e
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.api.service import Service
from app.config import REPO_ROOT
from app.main import create_app
from app.storage import ArtifactStore
from fastapi.testclient import TestClient

from training.convert_cghd import collect

CGHD = REPO_ROOT / "data" / "raw" / "cghd"
MODEL = REPO_ROOT / "models" / "yolo26n_circuits.onnx"
# one plain, one lined paper; both were rejected by the old blur threshold (C3) or read fine (C113)
PHOTOS = ["d10_C113_D1_P1", "d1_C3_D1_P1"]

pytestmark = pytest.mark.e2e


def _find(key: str) -> Path | None:
    if not CGHD.exists():
        return None
    return next((it.image for it in collect(CGHD)[0] if it.key == key), None)


@pytest.mark.parametrize("key", PHOTOS)
def test_photo_to_feedback(key: str, tmp_path: Path) -> None:
    photo = _find(key) if MODEL.exists() else None
    if photo is None:
        pytest.skip("detector model or CGHD photo not available")
    service = Service(
        store=ArtifactStore(tmp_path / "art"),
        checkpoint_path=str(tmp_path / "cp.sqlite"),
        db_url=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
    )
    with TestClient(create_app(service=service)) as c:
        ses = c.post("/v1/sessions", json={"student_id": "stu_e2e"}).json()["session_id"]
        sid = c.post(
            f"/v1/sessions/{ses}/submissions",
            files={"image": ("p.jpg", photo.read_bytes(), "image/jpeg")},
        ).json()["submission_id"]
        res = c.get(f"/v1/submissions/{sid}").json()
        if res["status"] == "needs_confirmation":
            _, interrupts = service.snapshot(sid)
            answers = {q["id"]: (q["options"] or [""])[0] for q in interrupts[0].value["questions"]}
            c.post(f"/v1/submissions/{sid}/confirmations", json={"answers": answers})
            res = c.get(f"/v1/submissions/{sid}").json()

        assert res["status"] == "complete"
        assert res["sim"]["ok"]
        # truth contract: every message points at a violation the checker produced
        ids = {v["id"] for v in res["violations"]}
        assert res["messages"] and {m["violation_id"] for m in res["messages"]} <= ids
        assert "C06_OPEN_CIRCUIT" not in {v["check_id"] for v in res["violations"]}
        assert c.post(f"/v1/submissions/{sid}/tutor", json={"text": ""}).status_code == 200
