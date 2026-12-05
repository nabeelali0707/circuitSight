"""Config loading: every threshold lives in config/*.yaml and is loaded once.

The SHA-256 of each loaded file is recorded so results can list exact config versions.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = Path(os.environ.get("CIRCUITSIGHT_CONFIG_DIR", REPO_ROOT / "config"))
PROMPTS_DIR = REPO_ROOT / "prompts"
SKILLS_PATH = Path(__file__).resolve().parent / "mastery" / "skills.yaml"


def _load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    return _load(CONFIG_DIR / name)


def thresholds() -> dict[str, Any]:
    return load_yaml("thresholds.yaml")


def components_cfg() -> dict[str, Any]:
    return load_yaml("components.yaml")


@lru_cache(maxsize=1)
def checks_catalogue() -> dict[str, dict[str, Any]]:
    data = load_yaml("checks.yaml")
    return {c["id"]: c for c in data["checks"]}


@lru_cache(maxsize=1)
def skills() -> dict[str, dict[str, Any]]:
    return dict(_load(SKILLS_PATH)["skills"])


@lru_cache(maxsize=None)
def file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def config_versions() -> dict[str, str]:
    out = {
        f"config/{p.name}": file_hash(str(p)) for p in sorted(CONFIG_DIR.glob("*.yaml"))
    }
    out["skills.yaml"] = file_hash(str(SKILLS_PATH))
    return out
