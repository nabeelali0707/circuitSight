"""Deterministic simulation + checks layer: the source of truth (docs/06)."""

from app.sim.checks import CheckContext, run_checks
from app.sim.edits import Edit, apply_edit, delta
from app.sim.spice import simulate

__all__ = ["CheckContext", "Edit", "apply_edit", "delta", "run_checks", "simulate"]
