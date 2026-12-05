"""Per-submission artifact store (docs/09 §4). Local disk in dev; URIs are file paths."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from app.config import REPO_ROOT

_SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")


class ArtifactStore:
    def __init__(self, base: str | Path | None = None) -> None:
        self.base = Path(base or os.environ.get("ARTIFACT_DIR", REPO_ROOT / "data")).resolve()

    def _dir(self, sid: str) -> Path:
        if not _SAFE.match(sid):
            raise ValueError("invalid submission id")
        d = self.base / sid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, sid: str, name: str, data: bytes | str) -> str:
        if not _SAFE.match(name):
            raise ValueError("invalid artifact name")
        path = self._dir(sid) / name
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_bytes(data)
        return str(path)

    def read(self, uri: str) -> bytes:
        path = Path(uri).resolve()
        if self.base not in path.parents:
            raise ValueError("artifact outside store")
        return path.read_bytes()

    def delete(self, sid: str) -> None:
        if _SAFE.match(sid):
            shutil.rmtree(self.base / sid, ignore_errors=True)
