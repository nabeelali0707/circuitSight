"""Ablations of S (docs/11 §3), applied as patches that exist only while the eval runs.

Production code has no eval switches. Each ablation swaps one piece for the duration of a run:
  a  geometry-only polarity (no VLM votes)
  b  no mirrored VLM vote (vote A only; the 2-vote rule then needs geometry and A to agree)
  c  no simulation: structural checks only (no counterfactual flip, no current-based checks)
  e  no gap bridging in wire tracing
(d, "no verbalizer validator", changes feedback text, not the reported pairs: it is measured on
LLM bundles directly, not with this runner.)
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest import mock

ABLATIONS = {
    "a": "geometry-only polarity",
    "b": "no mirrored VLM vote",
    "c": "structural checks only (no simulation)",
    "e": "no gap bridging",
}


def _perceiver_factory(voter: bool, mirror: bool) -> Any:
    from app.graph.perceiver import PipelinePerceiver

    original = PipelinePerceiver.from_env.__func__  # type: ignore[attr-defined]

    def from_env(cls: type[PipelinePerceiver]) -> PipelinePerceiver:
        p = original(cls)
        if not voter:
            p.voter = None
        p.mirror_vote = mirror
        return p

    return classmethod(from_env)


@contextmanager
def ablation(code: str | None) -> Iterator[None]:
    if code is None:
        yield
        return
    if code not in ABLATIONS:
        raise SystemExit(f"unknown ablation {code!r}; choose from {sorted(ABLATIONS)}")
    with ExitStack() as stack:
        if code in ("a", "b"):
            from app.graph.perceiver import PipelinePerceiver

            stack.enter_context(
                mock.patch.object(
                    PipelinePerceiver, "from_env", _perceiver_factory(code != "a", code != "b")
                )
            )
        elif code == "c":
            from app.graph.nodes import analysis
            from app.schemas import SimResult

            stack.enter_context(
                mock.patch.object(
                    analysis, "simulate", lambda nl: SimResult(ok=False, engine="none")
                )
            )
        elif code == "e":
            from app.config import thresholds
            from app.perception import wires

            patched = copy.deepcopy(thresholds())
            patched["wires"]["gap_px"] = 0
            stack.enter_context(mock.patch.object(wires, "thresholds", lambda: patched))
        yield


__all__ = ["ABLATIONS", "ablation"]
