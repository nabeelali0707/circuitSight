"""Wire tracing: ink mask + components -> groups of electrically joined terminals (docs/05 §4).

1. Mask component boxes out of the ink; what remains is mostly wire.
2. Skeletonize, classify pixels by 8-neighbour degree, cluster non-degree-2 pixels into nodes.
3. Trace degree-2 chains between nodes into segments (polyline + end directions).
4. Prune short spurs.
5. Junction vs crossover at nodes with >= 4 segments: a detected junction dot or a filled ink
   blob means connected; a thin crossing means crossover (pair the straightest continuations);
   in between -> Ambiguity(junction_vs_crossover). Degree-3 (T) nodes are connected.
5b. Detected crossover boxes (hump or plain crossings): the ink inside is erased, the four stubs
   that end at the box are paired straight through (left-right, top-bottom). A junction dot or a
   filled blob inside the box conflicts with "just crossing" -> Ambiguity(junction_vs_crossover).
6. Gap bridging: an endpoint whose outward direction points at another endpoint or at a wire
   within `gap_px` is joined to it (KD-tree search, angle test). A bridge may not pass through a
   component box.
7. Terminal attachment: nearest skeleton pixel within `attach_px`. Nothing nearby ->
   Ambiguity(dangling_wire). A wire that touches only one terminal is also flagged.

Connectivity is computed with union-find over (segment-end -> node) labels, so splitting an X
node for a crossover is just a relabelling of its segment ends.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from app.config import thresholds
from app.perception.netlist import UnionFind
from app.perception.ruling import remove_dashes, remove_ruling
from app.schemas import Ambiguity, Component

BoolImg = npt.NDArray[np.bool_]
Pixel = tuple[int, int]  # (row, col)

_OFFSETS: list[Pixel] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class Segment:
    a: int  # node id at start
    b: int  # node id at end
    pixels: list[Pixel]
    dir_a: tuple[float, float] = (0.0, 0.0)  # unit (dx, dy) leaving node a into the segment
    dir_b: tuple[float, float] = (0.0, 0.0)

    @property
    def length(self) -> int:
        return len(self.pixels)


@dataclass
class WireResult:
    groups: list[set[str]]
    ambiguities: list[Ambiguity] = field(default_factory=list)
    unattached: list[str] = field(default_factory=list)
    skeleton: BoolImg | None = None
    debug: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ graph construction


def mask_components(ink: BoolImg, components: list[Component], pad: int) -> BoolImg:
    wires = ink.copy()
    h, w = ink.shape
    for c in components:
        if c.kind == "junction":
            continue
        x1, y1, x2, y2 = c.bbox
        r1, r2 = max(0, int(y1) - pad), min(h, int(math.ceil(y2)) + pad)
        c1, c2 = max(0, int(x1) - pad), min(w, int(math.ceil(x2)) + pad)
        wires[r1:r2, c1:c2] = False
    return wires


def mask_boxes(ink: BoolImg, boxes: list[tuple[float, float, float, float]], pad: int) -> BoolImg:
    out = ink.copy()
    h, w = ink.shape
    for x1, y1, x2, y2 in boxes:
        out[
            max(0, int(y1) - pad) : min(h, int(math.ceil(y2)) + pad),
            max(0, int(x1) - pad) : min(w, int(math.ceil(x2)) + pad),
        ] = False
    return out


def segment_hits_box(
    p: tuple[float, float], q: tuple[float, float], box: tuple[float, float, float, float]
) -> bool:
    """True if the straight segment p-q passes through the box (Liang-Barsky clipping)."""
    x1, y1, x2, y2 = box
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, p[0] - x1), (dx, x2 - p[0]), (-dy, p[1] - y1), (dy, y2 - p[1])):
        if pk == 0:
            if qk < 0:
                return False
            continue
        t = qk / pk
        if pk < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def _neighbours(skel: BoolImg, p: Pixel) -> list[Pixel]:
    h, w = skel.shape
    out = []
    for dr, dc in _OFFSETS:
        r, c = p[0] + dr, p[1] + dc
        if 0 <= r < h and 0 <= c < w and skel[r, c]:
            out.append((r, c))
    return out


def _unit(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 0 else (0.0, 0.0)


def build_segment_graph(
    skel: BoolImg, dir_px: int
) -> tuple[dict[int, list[Pixel]], list[Segment], npt.NDArray[np.int32]]:
    """Return (node id -> pixels, segments, node label image)."""
    kernel = np.ones((3, 3), np.uint8)
    deg = cv2.filter2D(skel.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT) - 1
    deg = np.where(skel, deg, 0)
    node_mask = skel & (deg != 2)

    # pure loops have no node pixel: seed one per component
    n_cc, cc = cv2.connectedComponents(skel.astype(np.uint8), connectivity=8)
    for lbl in range(1, n_cc):
        comp = cc == lbl
        if not (node_mask & comp).any():
            r, c = np.argwhere(comp)[0]
            node_mask[r, c] = True

    n_nodes, labels = cv2.connectedComponents(node_mask.astype(np.uint8), connectivity=8)
    labels = labels.astype(np.int32)
    nodes: dict[int, list[Pixel]] = {i: [] for i in range(1, n_nodes)}
    for r, c in np.argwhere(node_mask):
        nodes[int(labels[r, c])].append((int(r), int(c)))

    visited: set[Pixel] = set()
    seen_direct: set[tuple[Pixel, Pixel]] = set()
    segments: list[Segment] = []
    for nid, pix in nodes.items():
        for p in pix:
            for q in _neighbours(skel, p):
                ql = int(labels[q])
                if ql == nid:
                    continue
                if ql > 0:  # node pixel adjacent to another node: zero-length segment
                    key = (min(p, q), max(p, q))
                    if key not in seen_direct:
                        seen_direct.add(key)
                        segments.append(Segment(nid, ql, [p, q]))
                    continue
                if q in visited:
                    continue
                path = [p, q]
                visited.add(q)
                prev, cur = p, q
                end_node = 0
                while True:
                    nxt = [n for n in _neighbours(skel, cur) if n != prev and n not in path[-3:]]
                    node_n = [n for n in nxt if labels[n] > 0 and labels[n] != 0]
                    free_n = [n for n in nxt if labels[n] == 0 and n not in visited]
                    if node_n and (not free_n or labels[node_n[0]] != nid or len(path) > 2):
                        path.append(node_n[0])
                        end_node = int(labels[node_n[0]])
                        break
                    if not free_n:
                        end_node = nid  # dead end inside a loop; close on self
                        break
                    prev, cur = cur, free_n[0]
                    visited.add(cur)
                    path.append(cur)
                segments.append(Segment(nid, end_node, path))

    for s in segments:
        k = min(dir_px, len(s.pixels) - 1)
        if k <= 0:
            continue
        (r0, c0), (rk, ck) = s.pixels[0], s.pixels[k]
        s.dir_a = _unit(ck - c0, rk - r0)
        (r1, c1), (rj, cj) = s.pixels[-1], s.pixels[-1 - k]
        s.dir_b = _unit(cj - c1, rj - r1)
    return nodes, segments, labels


def prune_spurs(
    nodes: dict[int, list[Pixel]],
    segments: list[Segment],
    spur_len: int,
    protected: set[int],
) -> list[Segment]:
    """Drop short segments hanging off a branch node from a free endpoint (one pass)."""
    degree: dict[int, int] = {}
    for s in segments:
        degree[s.a] = degree.get(s.a, 0) + 1
        degree[s.b] = degree.get(s.b, 0) + 1
    kept = []
    for s in segments:
        ends = [(s.a, s.b), (s.b, s.a)]
        spur = any(
            degree.get(e, 0) == 1 and degree.get(o, 0) >= 3 and e not in protected for e, o in ends
        )
        if spur and s.length < spur_len:
            continue
        kept.append(s)
    return kept


# ------------------------------------------------------------------ junction logic


def _node_center(pix: list[Pixel]) -> tuple[float, float]:
    arr = np.array(pix, dtype=np.float64)
    r, c = arr.mean(axis=0)
    return float(c), float(r)  # (x, y)


def stroke_width(ink: BoolImg, skel: BoolImg) -> float:
    """Median stroke width: twice the distance-to-background along the skeleton."""
    if not skel.any():
        return 1.0
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    return max(1.0, 2.0 * float(np.median(dt[skel])))


def fill_ratio(ink: BoolImg, center: tuple[float, float], radius: float) -> float:
    h, w = ink.shape
    x, y = center
    r = max(2, int(round(radius)))
    y1, y2, x1, x2 = (
        max(0, int(y) - r),
        min(h, int(y) + r + 1),
        max(0, int(x) - r),
        min(w, int(x) + r + 1),
    )
    yy, xx = np.mgrid[y1:y2, x1:x2]
    disk = (yy - y) ** 2 + (xx - x) ** 2 <= r * r
    if not disk.any():
        return 0.0
    return float(ink[y1:y2, x1:x2][disk].mean())


def blob_ratio(ink: BoolImg, center: tuple[float, float], radius: float, sw: float) -> float:
    """Thickest ink near ``center`` relative to a plain stroke (a drawn dot scores >> 1)."""
    h, w = ink.shape
    x, y = center
    r = max(2, int(round(radius)))
    y1, y2 = max(0, int(y) - r), min(h, int(y) + r + 1)
    x1, x2 = max(0, int(x) - r), min(w, int(x) + r + 1)
    patch = np.pad(ink[y1:y2, x1:x2].astype(np.uint8), 1)
    if not patch.any():
        return 0.0
    dt = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
    return 2.0 * float(dt.max()) / max(sw, 1.0)


def _pairing(dirs: list[tuple[float, float]]) -> list[tuple[int, int]]:
    """Pair 4 segment ends so each pair is the straightest continuation (d_i ~ -d_j)."""
    idx = list(range(len(dirs)))
    best: list[tuple[int, int]] = []
    best_cost = float("inf")
    first = idx[0]
    for partner in idx[1:]:
        rest = [i for i in idx if i not in (first, partner)]
        pairs = [(first, partner), (rest[0], rest[1])]
        cost = sum(1.0 + dirs[i][0] * dirs[j][0] + dirs[i][1] * dirs[j][1] for i, j in pairs)
        if cost < best_cost:
            best_cost, best = cost, pairs
    return best


STRIP_MIN_NET_PX = 20


def _strip_attach(
    xy: tuple[float, float],
    box: tuple[float, float, float, float] | None,
    sk_pts: npt.NDArray[np.int_],
    key_of: Callable[[int, int], str | None],
    uf: UnionFind,
    reach: float,
    pad: float,
) -> int | None:
    """Row of the wire pixel that a far-off terminal should attach to, or None.

    The terminal point is a guess at the middle of a box edge, but the wire often leaves the
    symbol at a corner. Look in the strip straight out of that edge (as wide as the box, up to
    `reach` px beyond it) and take the nearest wire pixel. When wire pieces that are not yet one
    net are almost equally near, nothing is chosen, so the end stays "dangling" and is asked about.
    """
    if box is None or reach <= 0 or len(sk_pts) == 0:
        return None
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nx, ny = (xy[0] - cx) / max(1.0, (x2 - x1) / 2), (xy[1] - cy) / max(1.0, (y2 - y1) / 2)
    xs, ys = sk_pts[:, 1].astype(np.float64), sk_pts[:, 0].astype(np.float64)
    if abs(nx) >= abs(ny):  # left or right edge
        beyond = (xs - x2) if nx > 0 else (x1 - xs)
        across = (ys >= y1 - 4) & (ys <= y2 + 4)
    else:  # top or bottom edge
        beyond = (ys - y2) if ny > 0 else (y1 - ys)
        across = (xs >= x1 - 4) & (xs <= x2 + 4)
    ok = np.nonzero(across & (beyond >= -pad - 1) & (beyond <= reach))[0]
    if len(ok) == 0:
        return None
    dist = np.hypot(xs[ok] - xy[0], ys[ok] - xy[1])
    order = np.argsort(dist)
    sizes = _net_sizes(sk_pts, key_of, uf)
    best: int | None = None
    best_root, best_dist = "", 0.0
    for j in order:
        key = key_of(int(sk_pts[ok[j]][0]), int(sk_pts[ok[j]][1]))
        if key is None:
            continue
        root = uf.find(key)
        # a crumb of a few pixels (paper dash, stroke tail) is neither a wire nor a rival
        if sizes.get(root, 0) < STRIP_MIN_NET_PX:
            continue
        if best is None:
            best, best_root, best_dist = int(ok[j]), root, float(dist[j])
        elif dist[j] > best_dist + 6:
            break
        elif root != best_root:
            return None
    return best


def _net_sizes(
    sk_pts: npt.NDArray[np.int_],
    key_of: Callable[[int, int], str | None],
    uf: UnionFind,
) -> Counter[str]:
    """Number of skeleton pixels in each net."""
    keys = (key_of(int(r), int(c)) for r, c in sk_pts)
    return Counter(uf.find(k) for k in keys if k is not None)


# ------------------------------------------------------------------ main entry


def trace_wires(
    ink: BoolImg,
    components: list[Component],
    crossovers: list[tuple[float, float, float, float]] | None = None,
) -> WireResult:
    cfg = thresholds()["wires"]
    imp = thresholds()["impact"]
    crossovers = crossovers or []
    wires = mask_components(ink, components, int(cfg["component_pad_px"]))
    wires = mask_boxes(wires, crossovers, int(cfg.get("crossover_pad_px", 4)))
    ruling_cfg = cfg.get("ruling", {})
    n_ruling = 0
    if ruling_cfg.get("enabled") and components:
        wires, n_ruling = remove_ruling(wires, [c.bbox for c in components], ruling_cfg)
    n_dashes = 0
    if cfg.get("dashes", {}).get("enabled"):
        wires, n_dashes = remove_dashes(wires, cfg["dashes"])
    solid = [c.bbox for c in components if c.kind != "junction"]
    skel: BoolImg = skeletonize(wires).astype(bool)  # type: ignore[no-untyped-call]
    nodes, segments, labels = build_segment_graph(skel, int(cfg["dir_sample_px"]))

    terminals = [(t.id, t.xy) for c in components for t in c.terminals]
    sk_pts = np.argwhere(skel)  # (row, col)
    tree = cKDTree(sk_pts[:, ::-1]) if len(sk_pts) else None  # query with (x, y)

    # nodes near a terminal are protected from spur pruning
    protected: set[int] = set()
    if tree is not None:
        for _, xy in terminals:
            d, i = tree.query(xy)
            if d <= float(cfg["attach_px"]):
                lbl = int(labels[tuple(sk_pts[i])])
                if lbl > 0:
                    protected.add(lbl)
    segments = prune_spurs(nodes, segments, int(cfg["spur_len_px"]), protected)

    # pixel -> segment index (interior) for attachment and bridging
    pix_seg: dict[Pixel, int] = {}
    for si, s in enumerate(segments):
        for p in s.pixels:
            if labels[p] == 0:
                pix_seg[p] = si

    # segment-end labels: (segment index, 0|1) -> union-find key
    end_key: dict[tuple[int, int], str] = {}
    incident: dict[int, list[tuple[int, int]]] = {}
    for si, s in enumerate(segments):
        end_key[(si, 0)] = f"n{s.a}"
        end_key[(si, 1)] = f"n{s.b}"
        incident.setdefault(s.a, []).append((si, 0))
        incident.setdefault(s.b, []).append((si, 1))

    sw = stroke_width(wires, skel)
    dots = [
        ((c.bbox[0] + c.bbox[2]) / 2, (c.bbox[1] + c.bbox[3]) / 2)
        for c in components
        if c.kind == "junction"
    ]
    pending_junctions: list[tuple[str, str, tuple[float, float]]] = []
    junction_log: list[dict[str, Any]] = []

    for nid, ends in incident.items():
        if len(ends) < 4:
            continue
        center = _node_center(nodes[nid])
        has_dot = any(math.dist(center, d) <= float(cfg["junction_dot_dist_px"]) for d in dots)
        radius = float(cfg["junction_radius_strokes"]) * sw
        fill = fill_ratio(ink, center, radius)
        blob = blob_ratio(ink, center, radius, sw)
        if (
            has_dot
            or blob >= float(cfg["junction_blob_ratio"])
            or fill >= float(cfg["junction_fill_hi"])
        ):
            decision = "connected"
        elif len(ends) == 4:
            decision = "crossover" if fill <= float(cfg["junction_fill_lo"]) else "ambiguous"
        else:
            decision = "connected"
        junction_log.append(
            {
                "node": nid,
                "center": center,
                "fill": round(fill, 3),
                "blob": round(blob, 2),
                "dot": has_dot,
                "decision": decision,
            }
        )
        if decision == "connected":
            continue
        dirs = [segments[si].dir_a if e == 0 else segments[si].dir_b for si, e in ends]
        pairs = _pairing(dirs)
        keys = []
        for k, (i, j) in enumerate(pairs):
            key = f"n{nid}#{k}"
            end_key[ends[i]] = key
            end_key[ends[j]] = key
            keys.append(key)
        if decision == "ambiguous":
            pending_junctions.append((keys[0], keys[1], center))

    uf = UnionFind()
    for si in range(len(segments)):
        uf.union(end_key[(si, 0)], end_key[(si, 1)])
    for nid in nodes:  # isolated nodes (no segments) still exist
        uf.add(f"n{nid}")

    # ---- detected crossovers: pair the stubs that end at the box straight through
    crossing_log: list[dict[str, Any]] = []
    for box in crossovers:
        decision = _pair_crossover_stubs(
            box, incident, nodes, end_key, uf, ink, sw, dots, cfg, pending_junctions
        )
        crossing_log.append({"box": box, "decision": decision})

    # ---- gap bridging: endpoint nodes (one incident segment)
    bridges: list[dict[str, Any]] = []
    gap = float(cfg["gap_px"])
    touch = float(cfg.get("touch_px", 0))
    cos_max = math.cos(math.radians(float(cfg["bridge_max_angle_deg"])))
    endpoints = []
    for nid, ends in incident.items():
        if len(ends) == 1:
            si, e = ends[0]
            d = segments[si].dir_a if e == 0 else segments[si].dir_b
            endpoints.append((nid, _node_center(nodes[nid]), (-d[0], -d[1]), end_key[ends[0]]))
    term_pts = [xy for _, xy in terminals]
    for _nid, xy, out_dir, key in endpoints:
        if out_dir == (0.0, 0.0) or tree is None:
            continue
        # an endpoint sitting on a terminal is an attachment, not a gap
        if any(math.dist(xy, t) <= float(cfg["attach_px"]) for t in term_pts):
            continue
        best: tuple[float, str] | None = None
        for i in tree.query_ball_point(xy, gap):
            r, c = int(sk_pts[i][0]), int(sk_pts[i][1])
            px, py = float(c), float(r)
            vx, vy = px - xy[0], py - xy[1]
            dist = math.hypot(vx, vy)
            if dist < 2:
                continue
            target = _pixel_key(labels, pix_seg, end_key, (r, c))
            if target is None or uf.find(target) == uf.find(key):
                continue
            # a stroke that ends right beside another wire touches it, whatever its angle
            # (a T or corner drawn in one pen stroke); farther gaps must continue straight
            if dist > touch and (vx * out_dir[0] + vy * out_dir[1]) / dist < cos_max:
                continue
            if any(segment_hits_box(xy, (px, py), b) for b in solid):
                continue  # a bridge never runs through a component
            if best is None or dist < best[0]:
                best = (dist, target)
        if best is not None:
            uf.union(key, best[1])
            bridges.append(
                {"from": xy, "dist": round(best[0], 1), "confidence": round(1 - best[0] / gap, 3)}
            )

    # ---- terminal attachment
    term_root: dict[str, str] = {}
    unattached: list[str] = []
    box_of = {t.id: c.bbox for c in components if c.kind != "junction" for t in c.terminals}
    for tid, xy in terminals:
        if tree is None:
            unattached.append(tid)
            continue
        d, i = tree.query(xy)
        if d > float(cfg["attach_px"]):
            i = _strip_attach(
                xy,
                box_of.get(tid),
                sk_pts,
                lambda r, c: _pixel_key(labels, pix_seg, end_key, (r, c)),
                uf,
                float(cfg.get("strip_reach_px", 0)),
                float(cfg["component_pad_px"]),
            )
            if i is None:
                unattached.append(tid)
                continue
        tkey = _pixel_key(labels, pix_seg, end_key, (int(sk_pts[i][0]), int(sk_pts[i][1])))
        if tkey is None:
            unattached.append(tid)
            continue
        term_root[tid] = uf.find(tkey)

    grouped: dict[str, set[str]] = {}
    for tid, root in term_root.items():
        grouped.setdefault(root, set()).add(tid)
    groups = list(grouped.values())

    # ---- ambiguities
    ambiguities: list[Ambiguity] = []
    region = _terminal_regions(components)
    for tid in unattached:
        ambiguities.append(
            Ambiguity(
                id=f"dangling:{tid}",
                kind="dangling_wire",
                region=region.get(tid, (0, 0, 0, 0)),
                question=f"Is the end of {tid.split('.')[0]} meant to be left unconnected?",
                options=["intentional", "perception_miss"],
                impact=float(imp["dangling_wire"]),
                component=tid.split(".")[0],
                terminals=[tid],
            )
        )
    for g in groups:
        if len(g) == 1:
            (tid,) = g
            ambiguities.append(
                Ambiguity(
                    id=f"dangling:{tid}",
                    kind="dangling_wire",
                    region=region.get(tid, (0, 0, 0, 0)),
                    question=f"The wire from {tid.split('.')[0]} seems to lead nowhere. "
                    "Is that on purpose?",
                    options=["intentional", "perception_miss"],
                    impact=float(imp["dangling_wire"]),
                    component=tid.split(".")[0],
                    terminals=[tid],
                )
            )
    for n, (k1, k2, center) in enumerate(pending_junctions):
        g1 = [t for t, r in term_root.items() if r == uf.find(k1)]
        g2 = [t for t, r in term_root.items() if r == uf.find(k2)]
        if not g1 or not g2 or uf.find(k1) == uf.find(k2):
            continue  # same net either way (impact 0) or touches no terminal
        x, y = center
        ambiguities.append(
            Ambiguity(
                id=f"junction:{n}",
                kind="junction_vs_crossover",
                region=(x - 15, y - 15, x + 15, y + 15),
                question="Do these two wires connect here, or just cross?",
                options=["connected", "crossover"],
                impact=float(imp["junction_different_nets"]),
                terminals=sorted(g1 + g2),
                merges={"connected": [[min(g1), min(g2)]]},
            )
        )

    return WireResult(
        groups=groups,
        ambiguities=ambiguities,
        unattached=unattached,
        skeleton=skel,
        debug={
            "junctions": junction_log,
            "crossovers": crossing_log,
            "bridges": bridges,
            "stroke_width": round(sw, 2),
            "n_segments": len(segments),
            "ruling_lines": n_ruling,
            "dashes_removed": n_dashes,
        },
    )


def _pair_crossover_stubs(
    box: tuple[float, float, float, float],
    incident: dict[int, list[tuple[int, int]]],
    nodes: dict[int, list[Pixel]],
    end_key: dict[tuple[int, int], str],
    uf: UnionFind,
    ink: BoolImg,
    sw: float,
    dots: list[tuple[float, float]],
    cfg: dict[str, Any],
    pending: list[tuple[str, str, tuple[float, float]]],
) -> str:
    """Join the wire stubs that end at a crossover box: left-right and top-bottom.

    Returns what was decided: "paired", "ambiguous" (a dot or blob conflicts with crossing) or
    "skipped" (no side has exactly one stub, so nothing is guessed). Wires are always paired
    straight through; "ambiguous" only adds the question whether the two wires also connect.
    """
    x1, y1, x2, y2 = box
    pad = float(cfg.get("crossover_pad_px", 4)) + float(cfg.get("crossover_stub_tol_px", 14))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = max(1.0, (x2 - x1) / 2), max(1.0, (y2 - y1) / 2)
    sides: dict[str, list[str]] = {"left": [], "right": [], "top": [], "bottom": []}
    for nid, ends in incident.items():
        if len(ends) != 1:
            continue
        x, y = _node_center(nodes[nid])
        if not (x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad):
            continue
        nx, ny = (x - cx) / hw, (y - cy) / hh
        side = (
            ("right" if nx > 0 else "left")
            if abs(nx) >= abs(ny)
            else ("bottom" if ny > 0 else "top")
        )
        sides[side].append(end_key[ends[0]])
    pairs = [
        (a[0], b[0])
        for a, b in ((sides["left"], sides["right"]), (sides["top"], sides["bottom"]))
        if len(a) == 1 and len(b) == 1
    ]
    if not pairs:
        return "skipped"
    radius = float(cfg["junction_radius_strokes"]) * sw
    center = (cx, cy)
    has_dot = any(x1 <= dx <= x2 and y1 <= dy <= y2 for dx, dy in dots)
    blob = blob_ratio(ink, center, radius, sw) >= float(cfg["junction_blob_ratio"])
    for a, b in pairs:
        uf.union(a, b)
    if len(pairs) == 2 and (has_dot or blob):
        # a drawn dot says the wires may connect after all: keep them apart, ask the student
        pending.append((pairs[0][0], pairs[1][0], center))
        return "ambiguous"
    return "paired"


def _pixel_key(
    labels: npt.NDArray[np.int32],
    pix_seg: dict[Pixel, int],
    end_key: dict[tuple[int, int], str],
    p: Pixel,
) -> str | None:
    lbl = int(labels[p])
    if lbl > 0:
        # a node pixel: any segment end at this node (split nodes keep their own keys)
        for (_, _), key in end_key.items():
            if key == f"n{lbl}":
                return key
        matches = [k for k in end_key.values() if k.startswith(f"n{lbl}#")]
        return matches[0] if matches else f"n{lbl}"
    si = pix_seg.get(p)
    return end_key[(si, 0)] if si is not None else None


def _terminal_regions(components: list[Component]) -> dict[str, tuple[float, float, float, float]]:
    out = {}
    for c in components:
        for t in c.terminals:
            x, y = t.xy
            out[t.id] = (x - 20, y - 20, x + 20, y + 20)
    return out


__all__ = [
    "WireResult",
    "mask_boxes",
    "segment_hits_box",
    "trace_wires",
    "build_segment_graph",
    "fill_ratio",
    "blob_ratio",
    "_pairing",
]
