"""B6: score the perception pipeline on the real-photo dev set (eval/datasets/dev/, gate G2).

Two modes per photo:
  gt    ground-truth boxes and classes from CGHD instead of the detector, no page warp.
        Isolates wire tracing + polarity from detection.
  full  the real pipeline (preprocess with page warp, detector, second look, polarity, wires).
Nothing is asked of a student: where the pipeline is unsure it keeps its best guess and the
photo is counted as "asked". Metrics compare the predicted nets with the reference nets:
  exact    graph isomorphism of components (kind) and nets; for diodes, LEDs and sources the
           terminal role (anode/cathode, pos/neg) must match, other parts are symmetric.
  relaxed  as above, with battery = dc source and polarized = plain capacitor.
  pairs    F1 over pairs of connected terminals (component-aligned by box overlap or identity).

    uv run python -m eval.real_dev --mode gt
    uv run python -m eval.real_dev --mode full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps" / "api"))

from app.graph.perceiver import PipelinePerceiver  # noqa: E402
from app.perception.detect import Detection  # noqa: E402
from app.perception.netlist import PerceptionError  # noqa: E402
from app.perception.preprocess import (  # noqa: E402
    Preprocessed,
    binarize,
    correct_illumination,
    decode_image,
    preprocess,
)

from training.convert_cghd import (  # noqa: E402
    CLASS_MAP,
    collect,
    contained_overrides,
    load_class_map,
    load_contained_remaps,
)

DEV_DIR = ROOT / "eval" / "datasets" / "dev"
POLARIZED = {"diode", "led", "battery", "dc_source"}
RELAX = {"battery": "source", "dc_source": "source", "capacitor_polarized": "capacitor"}


def norm_kind(kind: str, relaxed: bool) -> str:
    k = "switch" if kind.startswith("switch") else kind
    if k == "capacitor_polarized":
        k = "capacitor_polarized"
    return RELAX.get(k, k) if relaxed else k


def graph(nets: list[list[tuple[str, str, str]]], relaxed: bool) -> nx.Graph:
    """nets: list of terminals (component id, kind, role). Edge label = roles of that component
    on that net (only for polarized kinds), so shorted parts and reversed diodes both show."""
    g = nx.Graph()
    for i, net in enumerate(nets):
        g.add_node(("net", i), kind="net")
        per: dict[str, list[str]] = defaultdict(list)
        for cid, kind, role in net:
            nk = norm_kind(kind, relaxed)
            g.add_node(("comp", cid), kind=nk)
            per[cid].append(role if kind in POLARIZED else "-")
        for cid, roles in per.items():
            g.add_edge(("comp", cid), ("net", i), role=tuple(sorted(roles)))
    return g


def same(a: nx.Graph, b: nx.Graph) -> bool:
    return bool(
        nx.is_isomorphic(
            a,
            b,
            node_match=lambda x, y: x["kind"] == y["kind"],
            edge_match=lambda x, y: x["role"] == y["role"],
        )
    )


def pair_set(
    nets: list[list[tuple[str, str, str]]], idmap: dict[str, str]
) -> set[frozenset[tuple[str, str]]]:
    out: set[frozenset[tuple[str, str]]] = set()
    for net in nets:
        items = [(idmap.get(c, "?" + c), r if k in POLARIZED else "-") for c, k, r in net]
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                if a[0] != b[0]:
                    out.add(frozenset((a, b)))
    return out


def prf(p: set[Any], g: set[Any]) -> float:
    if not p and not g:
        return 1.0
    tp = len(p & g)
    if tp == 0:
        return 0.0
    pr, rc = tp / len(p), tp / len(g)
    return 2 * pr * rc / (pr + rc)


def gold_nets(ann: dict) -> list[list[tuple[str, str, str]]]:
    comps = ann["components"]
    out = []
    for net in ann["nets"]:
        out.append(
            [(t.split(".")[0], comps[t.split(".")[0]]["kind"], t.split(".")[1]) for t in net]
        )
    return out


def pred_nets(comps: list, groups: list[set[str]]) -> list[list[tuple[str, str, str]]]:
    def kind_of(c: Any) -> str:
        return "capacitor_polarized" if c.kind == "capacitor" and c.polarized else str(c.kind)

    info = {t.id: (c.id, kind_of(c), t.role) for c in comps for t in c.terminals}
    out = []
    for g in groups:
        net = [info[t] for t in sorted(g) if t in info and info[t][1] not in ("ground", "junction")]
        if len(net) >= 2:
            out.append(net)
    return out


def iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class GtDetector:
    weights_hash = "ground-truth"

    def __init__(self, dets: list[Detection]) -> None:
        self.dets = dets

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        return list(self.dets)


def gt_detections(
    item: Any, cmap: dict, rules: list[Any], scale: float
) -> list[tuple[int, Detection]]:
    ov = contained_overrides(item, rules)
    out = []
    for i, b in enumerate(item.boxes):
        cls = ov.get(i) or cmap.get(b.name, "other")
        if cls == "other":
            continue
        box = tuple(float(v) * scale for v in (b.x1, b.y1, b.x2, b.y2))
        out.append((i, Detection(cls, 1.0, box)))  # type: ignore[arg-type]
    return out


def run_photo(
    ann: dict[str, Any],
    item: Any,
    mode: str,
    perceiver: PipelinePerceiver,
    cmap: dict[str, str],
    rules: list[Any],
) -> dict[str, Any]:
    data = Path(item.image).read_bytes()
    row: dict[str, Any] = {k: ann[k] for k in ("photo", "drawing", "tier", "paper")}
    t0 = time.time()
    gold = gold_nets(ann)
    comps_ann = ann["components"]
    try:
        if mode == "gt":
            rgb = decode_image(data)
            with __import__("PIL.Image", fromlist=["Image"]).open(item.image) as im:
                from PIL import ImageOps

                w0 = ImageOps.exif_transpose(im).size[0]
            scale = rgb.shape[1] / w0
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            g2 = correct_illumination(gray)
            pp = Preprocessed(rgb, g2, binarize(g2), np.eye(3), {})
            dets = gt_detections(item, cmap, rules, scale)
            perceiver._detector = GtDetector([d for _, d in dets])
            box_to_ann = {
                tuple(
                    float(v) * scale
                    for v in (
                        item.boxes[c["box"]].x1,
                        item.boxes[c["box"]].y1,
                        item.boxes[c["box"]].x2,
                        item.boxes[c["box"]].y2,
                    )
                ): cid
                for cid, c in comps_ann.items()
            }
        else:
            pp = preprocess(data)
            scale = None
        out = perceiver.perceive(pp)
    except PerceptionError as exc:
        row.update(status="needs_retake", reason=str(exc), exact=0, relaxed=0, pairs=0.0, asked=1)
        return row
    pred = pred_nets(out.components, out.wire_groups)
    row["status"] = "ok"
    row["n_pred"] = len([c for c in out.components if c.kind not in ("ground", "junction")])
    row["n_gold"] = len(comps_ann)
    row["asked"] = int(bool(out.ambiguities))
    row["n_questions"] = len(out.ambiguities)
    row["question_kinds"] = sorted({a.kind for a in out.ambiguities})
    row["exact"] = int(same(graph(pred, False), graph(gold, False)))
    row["relaxed"] = int(same(graph(pred, True), graph(gold, True)))
    # component alignment for pair F1
    if mode == "gt":
        idmap = {c.id: box_to_ann.get(tuple(c.bbox), "?") for c in out.components}
    else:
        h = pp.homography
        from PIL import Image, ImageOps

        with Image.open(item.image) as im:
            w0 = ImageOps.exif_transpose(im).size[0]
        rgb0 = decode_image(data)  # same resize as preprocess
        sc = rgb0.shape[1] / w0
        idmap = {}
        used: set[str] = set()
        for c in sorted(out.components, key=lambda c: -c.det_conf):
            best, bid = 0.0, None
            for cid, ac in comps_ann.items():
                if cid in used:
                    continue
                b = item.boxes[ac["box"]]
                pts = np.array([[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]], float) * sc
                q = cv2.perspectiveTransform(pts[None], h)[0]
                gb = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
                v = iou(tuple(c.bbox), gb)
                if v > best:
                    best, bid = v, cid
            if bid is not None and best >= 0.3:
                idmap[c.id] = bid
                used.add(bid)
        miss = [cid for cid in comps_ann if cid not in {v for v in idmap.values()}]
        row["missed"] = miss
        row["extra"] = [
            c.id
            for c in out.components
            if c.id not in idmap and c.kind not in ("ground", "junction")
        ]
        wrong = [
            (idmap[c.id], c.kind, comps_ann[idmap[c.id]]["kind"])
            for c in out.components
            if c.id in idmap
            and norm_kind(c.kind, True) != norm_kind(comps_ann[idmap[c.id]]["kind"], True)
        ]
        row["wrong_kind"] = wrong
    gp = pair_set(gold, {c: c for c in comps_ann})
    row["pairs"] = round(prf(pair_set(pred, idmap), gp), 4)
    row["unattached"] = len([i for i in out.issues if "unattached" in i])
    row["seconds"] = round(time.time() - t0, 2)
    return row


def summarize(rows: list[dict]) -> None:
    def line(name: str, rs: list[dict]) -> str:
        n = len(rs)
        if not n:
            return f"{name:<22} n=0"
        ok = [r for r in rs if r["status"] == "ok"]
        noq = [r for r in ok if not r["asked"]]
        return (
            f"{name:<22} n={n:<3} exact {sum(r['exact'] for r in rs):>2}/{n} "
            f"relaxed {sum(r['relaxed'] for r in rs):>2}/{n} "
            f"pairs-F1 {np.mean([r['pairs'] for r in rs]):.2f} "
            f"| retake {n - len(ok)} | no-question photos {len(noq)}, exact among them "
            f"{sum(r['exact'] for r in noq)}/{len(noq)}"
        )

    print(line("ALL", rows))
    for key in ("tier", "paper"):
        for v in sorted({r[key] for r in rows}):
            print(line(f"{key}={v}", [r for r in rows if r[key] == v]))
    by_draw: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_draw[r["drawing"]].append(r)
    print(
        "per drawing (exact over photos):",
        {d: f"{sum(x['exact'] for x in v)}/{len(v)}" for d, v in sorted(by_draw.items())},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gt", "full"], required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    _, cmap = load_class_map(CLASS_MAP)
    rules = load_contained_remaps(CLASS_MAP)
    items = {it.key: it for it in collect(ROOT / "data" / "raw" / "cghd")[0]}
    anns = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(DEV_DIR.glob("*.json"))]
    if a.limit:
        anns = anns[: a.limit]
    perceiver = PipelinePerceiver()
    rows = []
    for k, ann in enumerate(anns):
        r = run_photo(ann, items[ann["photo"]], a.mode, perceiver, cmap, rules)
        rows.append(r)
        print(k, r["photo"], r["status"], "exact", r["exact"], "pairs", r["pairs"], flush=True)
    out = Path(a.out or ROOT / "docs" / "research" / f"b6-{a.mode}.json")
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    summarize(rows)


if __name__ == "__main__":
    main()
