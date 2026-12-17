"""Benchmark runner (docs/11 §3, §6).

    uv run python -m eval.run --split dev --system full
    uv run python -m eval.run --split variants --system oracle-netlist   # no photos needed
    uv run python -m eval.run --split test --all     # refused until preregistration is FROZEN

Split files `eval/splits/<split>.txt` list photo paths relative to `eval/datasets/`
(e.g. `dcs/led_r_9v__C04_D1/photo_d03_good.jpg`). The pseudo-split `variants` is every
variant folder without photos, for netlist-level systems.

Systems:
  oracle-netlist  checks on the ground-truth netlist (perception upper bound, sanity check)
  full            photo pipeline; questions answered by an oracle from ground truth (S)
  nohitl          photo pipeline; every question answered with its first option (S-noHITL)
  abstain         photo pipeline; any question -> abstain (S-abstain)
  b0              single VLM call on the photo (B0), needs a "frontier" LLM tier
  b1              VLM transcribes the netlist, then our simulation + checks run (B1)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))

from app.schemas import Netlist  # noqa: E402

from eval.score import ItemResult, Pair, error_type, summarize  # noqa: E402

DATASETS = ROOT / "eval" / "datasets"
SPLITS = ROOT / "eval" / "splits"
REPORTS = ROOT / "eval" / "reports"
PREREG = ROOT / "eval" / "preregistration.md"
SCORED = frozenset({"C03", "C04", "C05", "C06", "C07", "C08", "C10", "K01", "K02", "K03"})


# ------------------------------------------------------------------ items


def variant_dir(item: str) -> Path:
    p = DATASETS / item
    return p if p.is_dir() else p.parent


def load_items(split: str) -> list[str]:
    if split == "variants":
        return sorted(
            str(p.relative_to(DATASETS)).replace("\\", "/")
            for p in (DATASETS / "dcs").iterdir()
            if (p / "netlist.json").exists()
        )
    f = SPLITS / f"{split}.txt"
    if not f.exists():
        raise SystemExit(f"no split file {f}; build it with eval/splits/make_split.py")
    return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]


def gold_of(item: str) -> tuple[Netlist, set[Pair], list[str]]:
    d = variant_dir(item)
    nl = Netlist.model_validate_json((d / "netlist.json").read_text(encoding="utf-8"))
    gold = {(t, c) for t, c in json.loads((d / "errors.json").read_text(encoding="utf-8"))}
    claims = json.loads((d / "claims.json").read_text(encoding="utf-8"))
    return nl, gold, claims


def require_frozen_preregistration(split: str) -> None:
    """CLAUDE.md rule 5: the test split runs only after the preregistration is frozen."""
    if split != "test":
        return
    text = PREREG.read_text(encoding="utf-8") if PREREG.exists() else ""
    if not re.search(r"^\*\*Status:\*\*\s*FROZEN", text, re.M):
        raise SystemExit("refusing the test split: eval/preregistration.md is not FROZEN")


def _violation_pairs(violations: list[Any]) -> set[Pair]:
    return {
        (error_type(v.check_id), c)
        for v in violations
        for c in (v.components or [""])
        if error_type(v.check_id) in SCORED
    }


# ------------------------------------------------------------------ systems

System = Callable[[str], ItemResult]


def sys_oracle_netlist(item: str) -> ItemResult:
    from app.sim import simulate
    from app.sim.checks import run_checks
    from app.sim.claims import parse_claim

    nl, gold, claims = gold_of(item)
    t0 = time.perf_counter()
    vs = run_checks(nl, simulate(nl), [parse_claim(c) for c in claims])
    return ItemResult(item, gold, _violation_pairs(vs), latency_ms=_ms(t0))


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def _oracle_answer(question: dict[str, Any], state: Any, gold_nl: Netlist) -> str:
    """Pick the option whose resulting netlist is closest to the ground truth (truthful student)."""
    from app.graph.nodes.analysis import _apply_confirmations
    from app.perception.netlist import PerceptionError, build_netlist

    from eval.align import graph_distance

    options = question.get("options") or []
    if not options:  # free-text value question: read it from the aligned gold component
        return _oracle_value(question, state, gold_nl)
    best, best_d = options[0], float("inf")
    for opt in options:
        trial = state.model_copy(
            update={"confirmations": {**state.confirmations, question["id"]: opt}}
        )
        comps, groups = _apply_confirmations(trial)
        try:
            nl = build_netlist(comps, groups).netlist
        except PerceptionError:
            continue
        d = graph_distance(nl, gold_nl)
        if d < best_d:
            best, best_d = opt, d
    return str(best)


def _oracle_value(question: dict[str, Any], state: Any, gold_nl: Netlist) -> str:
    from app.graph.nodes.analysis import _apply_confirmations
    from app.perception.netlist import build_netlist

    from eval.align import align_netlists

    comps, groups = _apply_confirmations(state)
    mapping = align_netlists(build_netlist(comps, groups).netlist, gold_nl)
    gid = mapping.get(question.get("component") or "")
    gold_c = next((c for c in gold_nl.components if c.id == gid), None)
    return f"{gold_c.value_si:g}" if gold_c and gold_c.value_si is not None else ""


def _photo_system(policy: str) -> System:
    def run(item: str) -> ItemResult:
        from app.graph.checkpoint import checkpoint_serde
        from app.graph.graph import build_analysis_graph, to_result
        from app.graph.perceiver import PipelinePerceiver
        from app.graph.state import AnalysisState
        from app.storage import ArtifactStore
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.types import Command

        from eval.align import align_netlists, map_pairs

        gold_nl, gold, claims = gold_of(item)
        store = ArtifactStore(ROOT / "data" / "eval-artifacts")
        graph = build_analysis_graph(
            InMemorySaver(serde=checkpoint_serde()),
            perceiver=PipelinePerceiver.from_env(),
            store=store,
            llm=None,
        )
        sid = "sub_eval_" + re.sub(r"[^A-Za-z0-9]", "_", item)[-60:]
        uri = store.save(sid, "original.jpg", (DATASETS / item).read_bytes())
        cfg = {"configurable": {"thread_id": sid}}
        t0 = time.perf_counter()
        out = graph.invoke({"submission_id": sid, "image_uri": uri, "claims_raw": claims}, cfg)
        questions = 0
        while "__interrupt__" in out:
            qs = out["__interrupt__"][0].value["questions"]
            questions += len(qs)
            if policy == "abstain":
                st = AnalysisState.model_validate(graph.get_state(cfg).values)
                return ItemResult(
                    item,
                    gold,
                    None,
                    risk=st.risk,
                    latency_ms=_ms(t0),
                    questions=0,
                    meta={"reason": "would ask"},
                )
            st = AnalysisState.model_validate(graph.get_state(cfg).values)
            answers = {
                q["id"]: (
                    _oracle_answer(q, st, gold_nl)
                    if policy == "oracle"
                    else (q["options"][0] if q.get("options") else "")
                )
                for q in qs
            }
            out = graph.invoke(Command(resume=answers), cfg)
        res = to_result(out)
        latency = _ms(t0)
        if res.status != "complete" or res.netlist is None:
            return ItemResult(
                item,
                gold,
                None,
                latency_ms=latency,
                questions=questions,
                meta={"status": res.status, "reason": res.abstain_reason},
            )
        mapping = align_netlists(res.netlist, gold_nl)
        pred = map_pairs(_violation_pairs(res.violations), mapping)
        return ItemResult(
            item,
            gold,
            pred,
            latency_ms=latency,
            questions=questions,
            meta={"versions": res.versions},
        )

    return run


def sys_b0(item: str) -> ItemResult:
    from app.llm.client import get_client
    from pydantic import BaseModel

    from eval.align import align_by_label, map_pairs

    class B0Error(BaseModel):
        error_type: str
        components: list[str]
        explanation: str

    class B0Out(BaseModel):
        errors: list[B0Error]
        circuit_correct: bool

    client = get_client("frontier")
    if client is None:
        raise SystemExit("b0 needs LLM_PROVIDER_FRONTIER / LLM_MODEL_FRONTIER")
    gold_nl, gold, claims = gold_of(item)
    t0 = time.perf_counter()
    out = client.complete(
        "baseline_single_vlm",
        {"claims": "; ".join(claims) or "(none)"},
        B0Out,
        images=[(DATASETS / item).read_bytes()],
    )
    raw = {(e.error_type[:3], c) for e in out.errors for c in (e.components or [""])}
    raw = {p for p in raw if p[0] in SCORED}
    mapping = align_by_label({c for _, c in raw}, gold_nl)
    return ItemResult(item, gold, map_pairs(raw, mapping), latency_ms=_ms(t0))


def b1_netlist(raw: list[dict[str, Any]], claims_values: bool = True) -> Netlist | None:
    """VLM transcription -> Netlist via the builder; None if it is not a valid netlist."""
    from app.schemas import KIND_ROLES
    from app.sim.builder import build
    from app.sim.values import try_parse_si, unit_for_kind

    specs = []
    extra: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for c in raw:
        kind, cid, nets = c.get("kind"), str(c.get("id", "")), list(c.get("nets") or [])
        if kind not in KIND_ROLES or kind == "junction" or not cid or cid in seen:
            return None
        if len(nets) != len(KIND_ROLES[kind]):
            return None
        seen.add(cid)
        value = try_parse_si(c.get("value") or None, unit_for_kind(kind)) if claims_values else None
        specs.append((cid, kind, value, *[str(n) for n in nets]))
    if not specs:
        return None
    grounds = [s[3] for s in specs if s[1] == "ground"]
    try:
        return build(specs, ground=grounds[0] if grounds else None, **extra)
    except (ValueError, KeyError):
        return None


def sys_b1(item: str) -> ItemResult:
    from app.llm.client import get_client
    from app.sim import simulate
    from app.sim.checks import run_checks
    from app.sim.claims import parse_claim
    from pydantic import BaseModel

    from eval.align import align_netlists, map_pairs

    class B1Comp(BaseModel):
        id: str
        kind: str
        value: str
        nets: list[str]

    class B1Out(BaseModel):
        components: list[B1Comp]

    client = get_client("frontier")
    if client is None:
        raise SystemExit("b1 needs LLM_PROVIDER_FRONTIER / LLM_MODEL_FRONTIER")
    gold_nl, gold, claims = gold_of(item)
    t0 = time.perf_counter()
    out = client.complete(
        "baseline_netlist_vlm", {}, B1Out, images=[(DATASETS / item).read_bytes()]
    )
    nl = b1_netlist([c.model_dump() for c in out.components])
    if nl is None:
        return ItemResult(item, gold, None, latency_ms=_ms(t0), meta={"reason": "invalid netlist"})
    vs = run_checks(nl, simulate(nl), [parse_claim(c) for c in claims])
    pred = map_pairs(_violation_pairs(vs), align_netlists(nl, gold_nl))
    return ItemResult(item, gold, pred, latency_ms=_ms(t0))


SYSTEMS: dict[str, System] = {
    "oracle-netlist": sys_oracle_netlist,
    "full": _photo_system("oracle"),
    "nohitl": _photo_system("first"),
    "abstain": _photo_system("abstain"),
    "b0": sys_b0,
    "b1": sys_b1,
}
PHOTO_SYSTEMS = {"full", "nohitl", "abstain", "b0", "b1"}


# ------------------------------------------------------------------ reports


def versions() -> dict[str, str]:
    from app.config import config_versions
    from app.llm.prompts import prompt_versions

    v = {**config_versions(), **prompt_versions()}
    v["detector_onnx"] = os.environ.get("DETECTOR_ONNX", "models/yolo26n_circuits.onnx")
    return v


def write_report(
    split: str, system: str, items: list[ItemResult], ablation: str | None = None
) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = f"{system}+abl-{ablation}" if ablation else system
    base = REPORTS / f"{split}-{name}-{stamp}"
    summary = summarize(items)
    payload = {
        "split": split,
        "system": system,
        "ablation": ablation,
        "created": stamp,
        "versions": versions(),
        "summary": summary,
        "items": [
            {
                **asdict(it),
                "gold": sorted(it.gold),
                "pred": None if it.pred is None else sorted(it.pred),
            }
            for it in items
        ],
    }
    base.with_suffix(".json").write_text(
        json.dumps(payload, indent=1, default=str), encoding="utf-8"
    )
    md = [f"# {name} on {split} ({stamp})", "", "| metric | value |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in summary.items() if k != "per_type_recall"]
    md += ["", "| error type | recall |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in summary["per_type_recall"].items()]
    misses = [it for it in items if it.pred is None or it.pred != it.gold][:10]
    if misses:
        md += ["", "## First mismatches", ""]
        for it in misses:
            md.append(
                f"- `{it.sketch_id}`: gold {sorted(it.gold)} vs "
                f"{'ABSTAINED' if it.pred is None else sorted(it.pred)}"
            )
    base.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return base


def run(split: str, system: str, ablation: str | None = None) -> tuple[Path, dict[str, Any]]:
    from eval.ablations import ablation as apply_ablation

    require_frozen_preregistration(split)
    if split == "variants" and system in PHOTO_SYSTEMS:
        raise SystemExit(f"{system} needs photos; use a photo split")
    if ablation and system not in {"full", "nohitl", "abstain"}:
        raise SystemExit("ablations apply to the CircuitSight systems (full/nohitl/abstain)")
    with apply_ablation(ablation):
        items = [SYSTEMS[system](item) for item in load_items(split)]
    path = write_report(split, system, items, ablation)
    return path, summarize(items)


def main() -> None:
    ap = argparse.ArgumentParser(description="CircuitSight benchmark runner")
    ap.add_argument("--split", required=True)
    ap.add_argument("--system", choices=sorted(SYSTEMS))
    ap.add_argument("--all", action="store_true", help="every system")
    ap.add_argument("--ablation", choices=["a", "b", "c", "e"], help="ablation of S (docs/11)")
    args = ap.parse_args()
    systems = sorted(SYSTEMS) if args.all else [args.system or "full"]
    for s in systems:
        path, summary = run(args.split, s, args.ablation)
        print(
            f"{s}: micro_f1={summary['micro_f1']} coverage={summary['coverage']} "
            f"halluc={summary['hallucination_rate']} -> {path.with_suffix('.md')}"
        )


if __name__ == "__main__":
    main()
