"""Engine/session factory. DATABASE_URL defaults to SQLite in ./data (dev).

Schema: SQLite dev/test databases are created with `create_all`; every other database is
managed by Alembic (`uv run alembic upgrade head`, migrations in apps/api/migrations).
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import sessionmaker

from app.config import REPO_ROOT
from app.db.models import Base


def database_url() -> str:
    default = f"sqlite:///{(REPO_ROOT / 'data' / 'dev.db').as_posix()}"
    return os.environ.get("DATABASE_URL") or default


@cache
def get_engine(url: str | None = None) -> Engine:
    url = url or database_url()
    if url.startswith("sqlite:///") and ":memory:" not in url:
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {}
    )
    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _rec):  # type: ignore[no-untyped-def]
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    if url.startswith("sqlite"):
        Base.metadata.create_all(engine)  # dev/test convenience; Postgres uses Alembic only
    return engine


def session_factory(url: str | None = None) -> sessionmaker:  # type: ignore[type-arg]
    return sessionmaker(get_engine(url), expire_on_commit=False)
