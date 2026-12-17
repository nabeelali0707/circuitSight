"""CLI: analyse one image (or a netlist JSON) through the analysis graph.

    uv run python -m app.run photo.jpg --claim "V(R2)=4V" --claim "LED is on"
    uv run python -m app.run --netlist circuit.json --claim "I = 20mA"

Prints the AnalysisResult as JSON. If the graph asks for confirmation, the questions are
printed and the exit code is 3 (answer them through the API, or pass --answer ID=OPTION).
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph.checkpoint import checkpoint_serde
from app.graph.graph import build_analysis_graph, to_result
from app.llm.client import get_client
from app.perception.preprocess import strip_exif_jpeg
from app.schemas import Netlist
from app.storage import ArtifactStore


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="app.run")
    ap.add_argument("image", nargs="?", help="photo of a hand-drawn circuit")
    ap.add_argument("--netlist", help="netlist JSON instead of an image")
    ap.add_argument("--claim", action="append", default=[], help="student claim (repeatable)")
    ap.add_argument("--label", action="append", default=[], help="node label, e.g. out=N2")
    ap.add_argument("--answer", action="append", default=[], help="HITL answer ID=OPTION")
    ap.add_argument("--no-llm", action="store_true", help="template messages only")
    args = ap.parse_args(argv)
    if not args.image and not args.netlist:
        ap.error("give an image or --netlist")

    store = ArtifactStore()
    sid = "sub_" + secrets.token_hex(6)
    inputs: dict[str, object] = {
        "submission_id": sid,
        "claims_raw": args.claim,
        "labels": dict(kv.split("=", 1) for kv in args.label),
    }
    if args.netlist:
        inputs["netlist_input"] = Netlist.model_validate_json(Path(args.netlist).read_text())
    else:
        inputs["image_uri"] = store.save(
            sid, "original.jpg", strip_exif_jpeg(Path(args.image).read_bytes())
        )

    graph = build_analysis_graph(
        InMemorySaver(serde=checkpoint_serde()),
        store=store,
        llm=None if args.no_llm else get_client("strong"),
    )
    cfg = {"configurable": {"thread_id": sid}}
    out = graph.invoke(inputs, cfg)
    if "__interrupt__" in out and args.answer:
        out = graph.invoke(Command(resume=dict(a.split("=", 1) for a in args.answer)), cfg)
    interrupts = out.get("__interrupt__")
    result = to_result(out, interrupts)
    print(result.model_dump_json(indent=2))
    if interrupts:
        print(json.dumps(interrupts[0].value, indent=2), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
