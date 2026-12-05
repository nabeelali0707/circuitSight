"""Alembic: upgrade from empty, no drift against the models, downgrade back to empty."""

from __future__ import annotations

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from app.config import REPO_ROOT
from app.db.models import Base
from sqlalchemy import create_engine, inspect


def _cfg(url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.attributes["url"] = url
    return cfg


def test_upgrade_matches_models_and_downgrades(tmp_path) -> None:
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    command.upgrade(_cfg(url), "head")
    engine = create_engine(url)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == [], f"models changed without a migration: {diff}"
    tables = set(inspect(engine).get_table_names())
    assert {"submissions", "tutor_turns", "mastery_events"} <= tables
    command.downgrade(_cfg(url), "base")
    assert set(inspect(create_engine(url)).get_table_names()) <= {"alembic_version"}
