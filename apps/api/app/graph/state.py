"""LangGraph state for the analysis graph (docs/04 §2). Large artifacts are stored by URI."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from app.schemas import (
    Ambiguity,
    Claim,
    Component,
    FeedbackMessage,
    Net,
    Netlist,
    SimResult,
    Violation,
)


def merge_dict(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {**a, **b}


class AnalysisState(BaseModel):
    submission_id: str
    student_id: str = "stu_anon"
    image_uri: str | None = None
    claims_raw: list[str] = Field(default_factory=list)
    labels: dict[str, str] = Field(default_factory=dict)  # node label -> net id ("out" -> N2)
    student_level: str = "a_level"
    netlist_input: Netlist | None = None  # skip perception (eval, MCP, typed-in circuits)
    # perception
    quality: dict[str, Any] = Field(default_factory=dict)
    retake_tip: str | None = None
    warped_uri: str | None = None
    components: list[Component] = Field(default_factory=list)
    wire_groups: list[list[str]] = Field(default_factory=list)
    nets: list[Net] = Field(default_factory=list)
    perception_issues: list[str] = Field(default_factory=list)
    ambiguities: list[Ambiguity] = Field(default_factory=list)
    confirmations: dict[str, str] = Field(default_factory=dict)
    confirm_rounds: int = 0
    risk: float = 0.0
    # verification
    claims: list[Claim] = Field(default_factory=list)
    sim: SimResult | None = None
    violations: list[Violation] = Field(default_factory=list)
    skipped_checks: dict[str, str] = Field(default_factory=dict)
    # language
    messages: list[FeedbackMessage] = Field(default_factory=list)
    overall: str = ""
    verbalizer_report: dict[str, Any] = Field(default_factory=dict)
    status: Literal[
        "running", "needs_retake", "needs_confirmation", "abstained", "complete", "error"
    ] = "running"
    abstain_reason: str | None = None
    events: Annotated[list[dict[str, Any]], operator.add] = Field(default_factory=list)
    timings_ms: Annotated[dict[str, int], merge_dict] = Field(default_factory=dict)
    versions: Annotated[dict[str, str], merge_dict] = Field(default_factory=dict)

    def netlist(self) -> Netlist:
        return Netlist(
            components=self.components,
            nets=self.nets,
            ground_net="N0" if any(n.id == "N0" for n in self.nets) else None,
        )
