"""Analysis-graph nodes (docs/04 §3). Each returns a partial state update and one SSE event.

Domain errors become graph states (needs_retake / abstained), never exceptions to the client.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import cv2
from langgraph.types import interrupt

from app.config import config_versions, thresholds
from app.graph.perceiver import Perceiver
from app.graph.state import AnalysisState
from app.llm.client import LLMClient
from app.llm.prompts import prompt_versions
from app.llm.verbalizer import verbalize
from app.perception.netlist import PerceptionError, build_netlist
from app.perception.preprocess import preprocess, quality_verdict
from app.schemas import Ambiguity, Component, Netlist
from app.sim import CheckContext, simulate
from app.sim.checks import run_structural_and_sim, suppress_and_order
from app.sim.claims import compare_claims, parse_claims
from app.sim.edits import Edit, apply_edit
from app.sim.values import try_parse_si, unit_for_kind
from app.storage import ArtifactStore

Update = dict[str, Any]


def _timed(name: str, fn: Callable[[AnalysisState], Update]) -> Callable[[AnalysisState], Update]:
    def wrapper(state: AnalysisState) -> Update:
        t0 = time.perf_counter()
        out = fn(state)
        out.setdefault("timings_ms", {})[name] = int((time.perf_counter() - t0) * 1000)
        return out

    wrapper.__name__ = name
    return wrapper


def _event(node: str, **payload: Any) -> list[dict[str, Any]]:
    return [{"event": "node_finished", "node": node, "payload": payload}]


class Nodes:
    def __init__(
        self,
        perceiver: Perceiver,
        store: ArtifactStore,
        llm: LLMClient | None = None,
    ) -> None:
        self.perceiver = perceiver
        self.store = store
        self.llm = llm
        self._pp: dict[str, Any] = {}  # submission_id -> Preprocessed (in-process cache)

    # ---------------------------------------------------------------- perception
    def ingest(self, state: AnalysisState) -> Update:
        versions = {**config_versions(), **prompt_versions()}
        if state.netlist_input is not None:
            nl = state.netlist_input
            return {
                "components": nl.components,
                "nets": nl.nets,
                "versions": versions,
                "events": _event("ingest", mode="netlist"),
            }
        return {"versions": versions, "events": _event("ingest", mode="image")}

    def quality_gate(self, state: AnalysisState) -> Update:
        if state.netlist_input is not None:
            return {"events": _event("quality_gate", skipped=True)}
        try:
            pp = preprocess(self.store.read(state.image_uri or ""))
        except (PerceptionError, ValueError, OSError) as exc:
            return {
                "status": "needs_retake",
                "retake_tip": "I couldn't open that photo. Please try again.",
                "events": _event("quality_gate", ok=False, error=type(exc).__name__),
            }
        ok, tip = quality_verdict(pp.quality)
        self._pp[state.submission_id] = pp
        # the overlay's bboxes are in warped-page pixels: keep that image for the frontend
        _, jpg = cv2.imencode(".jpg", cv2.cvtColor(pp.rgb, cv2.COLOR_RGB2BGR))
        warped_uri = self.store.save(state.submission_id, "warped.jpg", jpg.tobytes())
        h, w = pp.rgb.shape[:2]
        update: Update = {
            "quality": pp.quality,
            "warped_uri": warped_uri,
            "events": _event("quality_gate", ok=ok, quality=pp.quality, size=[w, h]),
        }
        if not ok:
            update.update(status="needs_retake", retake_tip=tip)
        return update

    def perceive(self, state: AnalysisState) -> Update:
        if state.netlist_input is not None:
            return {"events": _event("perceive", skipped=True)}
        pp = self._pp.pop(state.submission_id, None)
        if pp is None:
            pp = preprocess(self.store.read(state.image_uri or ""))
        try:
            out = self.perceiver.perceive(pp)
        except PerceptionError as exc:
            return {
                "status": "abstained",
                "abstain_reason": f"I couldn't read this drawing ({exc}).",
                "events": _event("perceive", ok=False),
            }
        overlay = [
            {
                "component_id": c.id,
                "kind": c.kind,
                "bbox": c.bbox,
                "conf": c.det_conf,
                "polarity": c.polarity,
                "terminals": [t.model_dump() for t in c.terminals],
            }
            for c in out.components
        ]
        return {
            "components": out.components,
            "wire_groups": [sorted(g) for g in out.wire_groups],
            "ambiguities": out.ambiguities,
            "perception_issues": out.issues,
            "versions": out.versions,
            "events": _event("perceive", components=overlay),
        }

    def netlist(self, state: AnalysisState) -> Update:
        if state.netlist_input is not None and not state.confirmations:
            return {"events": _event("netlist", nets=[n.model_dump() for n in state.nets])}
        components, groups = _apply_confirmations(state)
        try:
            rep = build_netlist(components, groups)
        except PerceptionError as exc:
            return {
                "status": "abstained",
                "abstain_reason": str(exc),
                "events": _event("netlist", ok=False),
            }
        nl = rep.netlist
        return {
            "components": nl.components,
            "nets": nl.nets,
            "perception_issues": state.perception_issues + rep.issues,
            "events": _event("netlist", nets=[n.model_dump() for n in nl.nets]),
        }

    def validate_netlist(self, state: AnalysisState) -> Update:
        if len([c for c in state.components if c.kind not in ("ground", "junction")]) < 2:
            return {
                "status": "abstained",
                "abstain_reason": "I couldn't find a circuit here.",
                "events": _event("validate_netlist", ok=False),
            }
        missed = [
            a
            for a in state.ambiguities
            if a.kind == "dangling_wire" and state.confirmations.get(a.id) == "perception_miss"
        ]
        if missed:  # the student says a wire is there that we could not see: blame the ink
            where = ", ".join(t for a in missed for t in a.terminals) or "one terminal"
            return {
                "status": "abstained",
                "abstain_reason": f"I couldn't read the wire at {where}. Please retake the photo.",
                "events": _event("validate_netlist", ok=False),
            }
        unresolved = [a for a in state.ambiguities if a.id not in state.confirmations]
        # a missing value only makes numeric checks skip, so it never forces an abstention
        risk = round(sum(a.impact for a in unresolved if a.kind != "value_unreadable"), 6)
        return {
            "risk": risk,
            "events": _event("validate_netlist", risk=risk, unresolved=len(unresolved)),
        }

    def hitl_confirm(self, state: AnalysisState) -> Update:
        n = int(thresholds()["max_questions"])
        open_ = [a for a in state.ambiguities if a.id not in state.confirmations]
        top = sorted((a for a in open_ if a.kind != "value_unreadable"), key=lambda a: -a.impact)[
            :n
        ]
        # values are quick text fields and may be left empty (ADR-0016)
        top += [a for a in open_ if a.kind == "value_unreadable"]
        answers = interrupt(
            {"type": "confirmation_required", "questions": [a.model_dump() for a in top]}
        )
        valid = {a.id: a for a in top}
        clean = {
            k: str(v)
            for k, v in dict(answers or {}).items()
            if k in valid and (not valid[k].options or str(v) in valid[k].options)
        }
        return {
            "confirmations": {**state.confirmations, **clean},
            "confirm_rounds": state.confirm_rounds + 1,
            "events": [
                {
                    "event": "node_finished",
                    "node": "hitl_confirm",
                    "payload": {"answered": sorted(clean)},
                }
            ],
        }

    # ---------------------------------------------------------------- verification
    def parse_claims(self, state: AnalysisState) -> Update:
        claims = parse_claims(state.claims_raw)
        return {
            "claims": claims,
            "events": _event("parse_claims", claims=[c.model_dump() for c in claims]),
        }

    def simulate(self, state: AnalysisState) -> Update:
        sim = simulate(state.netlist())
        if sim.deck:
            self.store.save(state.submission_id, "deck.cir", sim.deck)
        return {
            "sim": sim,
            "versions": {"sim_engine": sim.engine},
            "events": _event("simulate", ok=sim.ok, engine=sim.engine, node_v=sim.node_v),
        }

    def checks(self, state: AnalysisState) -> Update:
        dangling = [
            a.terminals[0]
            for a in state.ambiguities
            if a.kind == "dangling_wire"
            and a.terminals
            and state.confirmations.get(a.id) == "intentional"
        ]
        ctx = CheckContext(confirmed_dangling=dangling)
        raw = run_structural_and_sim(state.netlist(), state.sim, ctx)
        return {
            "violations": raw,
            "skipped_checks": ctx.skipped,
            "events": _event("checks", n=len(raw)),
        }

    def compare_claims(self, state: AnalysisState) -> Update:
        ctx = CheckContext()
        kv = compare_claims(state.claims, state.netlist(), state.sim, ctx, state.labels)
        final = suppress_and_order(list(state.violations) + kv)
        self.store.save(
            state.submission_id,
            "violations.json",
            json.dumps([v.model_dump() for v in final], indent=1),
        )
        return {
            "violations": final,
            "skipped_checks": {**state.skipped_checks, **ctx.skipped},
            "events": _event("checks_final", violations=[v.model_dump() for v in final]),
        }

    # ---------------------------------------------------------------- language
    def verbalize(self, state: AnalysisState) -> Update:
        bundle, report = verbalize(
            state.violations, client=self.llm, student_level=state.student_level, hint_level=3
        )
        versions = {"verbalizer": report["source"]}
        if self.llm is not None:
            versions["llm_strong"] = self.llm.version
        return {
            "messages": bundle.messages,
            "overall": bundle.overall,
            "verbalizer_report": report,
            "versions": versions,
            "events": _event("verbalize", messages=[m.model_dump() for m in bundle.messages]),
        }

    def finalize(self, state: AnalysisState) -> Update:
        return {
            "status": "complete",
            "events": [{"event": "analysis_complete", "node": "finalize", "payload": {}}],
        }

    def abstain(self, state: AnalysisState) -> Update:
        reason = state.abstain_reason or "Some parts of the drawing were too unclear to check."
        return {
            "status": "abstained",
            "abstain_reason": reason,
            "events": [
                {"event": "analysis_complete", "node": "abstain", "payload": {"reason": reason}}
            ],
        }


def _apply_confirmations(state: AnalysisState) -> tuple[list[Component], list[set[str]]]:
    """Apply HITL answers: polarity flips, class answers (switch state, LED vs diode) and
    junction merges. Answers are ground truth."""
    groups = [set(g) for g in state.wire_groups]
    nl = Netlist(components=list(state.components), nets=[])
    by_id = {a.id: a for a in state.ambiguities}
    for aid, answer in state.confirmations.items():
        amb: Ambiguity | None = by_id.get(aid)
        if amb is None:
            continue
        if amb.kind == "polarity" and amb.component and answer == "reversed":
            nl = apply_edit(nl, Edit(op="flip", component=amb.component))
        if (
            amb.kind == "component_class"
            and amb.component
            and answer in ("switch_open", "switch_closed", "led", "diode")
        ):
            nl = Netlist(
                components=[
                    c.model_copy(update={"kind": answer}) if c.id == amb.component else c
                    for c in nl.components
                ],
                nets=[],
            )
        if amb.kind == "component_class" and amb.component and answer == "none":
            gone = amb.component  # the student says it is not an LED or diode: remove the symbol
            nl = Netlist(components=[c for c in nl.components if c.id != gone], nets=[])
            groups = [g - {t for t in g if t.startswith(f"{gone}.")} for g in groups]
            groups = [g for g in groups if g]
        if amb.kind == "value_unreadable" and amb.component:
            comp = nl.component(amb.component)
            si = try_parse_si(answer, unit_for_kind(comp.kind)) if comp else None
            if si is not None:  # an unparsable answer leaves the value missing (checks skip)
                nl = Netlist(
                    components=[
                        c.model_copy(update={"value_text": answer, "value_si": si})
                        if c.id == amb.component
                        else c
                        for c in nl.components
                    ],
                    nets=[],
                )
        for merge in amb.merges.get(answer, []):
            touched = [g for g in groups if g & set(merge)]
            merged = set(merge).union(*touched) if touched else set(merge)
            groups = [g for g in groups if g not in touched] + [merged]
    if state.netlist_input is not None and not state.wire_groups:
        groups = [set(n.terminals) for n in state.nets]
    return nl.components, groups


def route_after_quality(state: AnalysisState) -> str:
    return "end" if state.status == "needs_retake" else "perceive"


def route_after_perceive(state: AnalysisState) -> str:
    return "abstain" if state.status == "abstained" else "netlist"


def route_after_validate(state: AnalysisState) -> str:
    if state.status == "abstained":
        return "abstain"
    th = thresholds()
    values_open = state.confirm_rounds < 1 and any(
        a.kind == "value_unreadable" and a.id not in state.confirmations for a in state.ambiguities
    )
    if state.risk == 0 and not values_open:
        return "parse_claims"
    if state.confirm_rounds < 1 and state.risk <= float(th["hitl_max"]):
        return "hitl_confirm"
    if state.confirm_rounds >= 1 and state.risk <= float(th["residual_max"]):
        return "parse_claims"
    return "abstain"
