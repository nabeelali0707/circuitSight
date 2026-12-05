"""Pluggable perception front end: preprocessed image -> components, wire groups, ambiguities.

The default `PipelinePerceiver` chains detect -> polarity -> wires (docs/05 §2-4). Until a
trained detector exists (Gate G1), it raises PerceptionError, which the graph turns into an
honest abstention ("blame the ink, not the student"). Tests and the eval harness inject their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from app.perception.netlist import PerceptionError
from app.perception.preprocess import Preprocessed
from app.schemas import Ambiguity, Component


@dataclass
class PerceptionOutput:
    components: list[Component]
    wire_groups: list[set[str]]
    ambiguities: list[Ambiguity] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)


class Perceiver(Protocol):
    def perceive(self, pp: Preprocessed) -> PerceptionOutput: ...


class PipelinePerceiver:
    def perceive(self, pp: Preprocessed) -> PerceptionOutput:
        from app.perception.detect import Detector  # heavy import (onnxruntime) on demand

        detector = Detector.load()
        if detector is None:
            raise PerceptionError("detector model not installed")
        raise PerceptionError("wire tracing not implemented yet")
