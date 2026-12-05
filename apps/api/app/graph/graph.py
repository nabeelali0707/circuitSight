"""analysis_graph wiring (docs/04 §4)."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.graph.nodes.analysis import (
    Nodes,
    _timed,
    route_after_perceive,
    route_after_quality,
    route_after_validate,
)
from app.graph.perceiver import Perceiver, PipelinePerceiver
from app.graph.state import AnalysisState
from app.llm.client import LLMClient
from app.schemas import AnalysisResult
from app.storage import ArtifactStore

NODE_ORDER = [
    "ingest",
    "quality_gate",
    "perceive",
    "netlist",
    "validate_netlist",
    "hitl_confirm",
    "parse_claims",
    "simulate",
    "checks",
    "compare_claims",
    "verbalize",
    "finalize",
    "abstain",
]


def build_analysis_graph(
    checkpointer: Any,
    perceiver: Perceiver | None = None,
    store: ArtifactStore | None = None,
    llm: LLMClient | None = None,
) -> Any:
    nodes = Nodes(perceiver or PipelinePerceiver.from_env(), store or ArtifactStore(), llm)
    g = StateGraph(AnalysisState)
    for name in NODE_ORDER:
        g.add_node(name, _timed(name, getattr(nodes, name)))
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "quality_gate")
    g.add_conditional_edges(
        "quality_gate", route_after_quality, {"end": END, "perceive": "perceive"}
    )
    g.add_conditional_edges(
        "perceive", route_after_perceive, {"abstain": "abstain", "netlist": "netlist"}
    )
    g.add_edge("netlist", "validate_netlist")
    g.add_conditional_edges(
        "validate_netlist",
        route_after_validate,
        {"abstain": "abstain", "hitl_confirm": "hitl_confirm", "parse_claims": "parse_claims"},
    )
    g.add_edge("hitl_confirm", "netlist")
    g.add_edge("parse_claims", "simulate")
    g.add_edge("simulate", "checks")
    g.add_edge("checks", "compare_claims")
    g.add_edge("compare_claims", "verbalize")
    g.add_edge("verbalize", "finalize")
    g.add_edge("finalize", END)
    g.add_edge("abstain", END)
    return g.compile(checkpointer=checkpointer)


def to_result(values: dict[str, Any], interrupts: list[Any] | None = None) -> AnalysisResult:
    st = AnalysisState.model_validate(values)
    status = st.status
    ambiguities = st.ambiguities
    if interrupts:
        status = "needs_confirmation"
    overlay = [
        {
            "component_id": c.id,
            "kind": c.kind,
            "bbox": c.bbox,
            "conf": c.det_conf,
            "polarity": c.polarity,
            "terminals": [t.model_dump() for t in c.terminals],
        }
        for c in st.components
    ]
    reason = st.abstain_reason or (st.retake_tip if status == "needs_retake" else None)
    return AnalysisResult(
        submission_id=st.submission_id,
        status=status,
        image_uri=st.image_uri or "",
        warped_uri=st.warped_uri,
        overlay=overlay,
        netlist=st.netlist() if st.nets else None,
        sim=st.sim,
        violations=st.violations,
        messages=st.messages,
        abstain_reason=reason,
        ambiguities=ambiguities,
        timings_ms=st.timings_ms,
        versions=st.versions,
    )
