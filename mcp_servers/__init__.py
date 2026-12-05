"""MCP servers (ADR-0005, ADR-0007). Makes `app` importable when run from the repo root."""

import sys
from pathlib import Path

_API = str(Path(__file__).resolve().parents[1] / "apps" / "api")
if _API not in sys.path:
    sys.path.insert(0, _API)
