"""Wire-tracing tests on synthetic drawings covering the hard cases in docs/14."""

from __future__ import annotations

import cv2
import numpy as np
from app.perception.wires import _pairing, blob_ratio, fill_ratio, trace_wires
from app.schemas import Component, Terminal

W, H = 800, 600


def canvas() -> np.ndarray:
    return np.zeros((H, W), np.uint8)


def comp(
    cid: str, kind: str, box: tuple[int, int, int, int], roles=("a", "b"), axis: str = "h"
) -> Component:
    x1, y1, x2, y2 = box
    if axis == "h":
        pts = [(x1 - 3, (y1 + y2) / 2), (x2 + 3, (y1 + y2) / 2)]
    else:
        pts = [((x1 + x2) / 2, y1 - 3), ((x1 + x2) / 2, y2 + 3)]
    return Component(
        id=cid,
        kind=kind,
        bbox=(x1, y1, x2, y2),
        terminals=[
            Terminal(id=f"{cid}.{r}", role=r, xy=p) for r, p in zip(roles, pts, strict=True)
        ],
    )


def draw_box(img: np.ndarray, c: Component) -> None:
    x1, y1, x2, y2 = map(int, c.bbox)
    cv2.rectangle(img, (x1, y1), (x2, y2), 1, 3)  # symbol ink (masked away)


def line(img: np.ndarray, p, q, t: int = 3) -> None:
    cv2.line(img, tuple(map(int, p)), tuple(map(int, q)), 1, t)


def polyline(img: np.ndarray, pts, t: int = 3) -> None:
    for a, b in zip(pts, pts[1:], strict=False):
        line(img, a, b, t)


def loop_circuit(gap: bool = False, dangling: bool = False, spur: bool = False):
    img = canvas()
    v1 = comp("V1", "battery", (80, 250, 120, 350), roles=("pos", "neg"), axis="v")
    r1 = comp("R1", "resistor", (300, 80, 420, 120))
    d1 = comp("D1", "led", (680, 250, 720, 350), roles=("anode", "cathode"), axis="v")
    for c in (v1, r1, d1):
        draw_box(img, c)
    # V1.pos (100,247) up to y=100, right to R1.a (297,100)
    if gap:
        polyline(img, [(100, 247), (100, 100), (180, 100)])
        line(img, (190, 100), (297, 100))  # 10 px gap, collinear
    else:
        polyline(img, [(100, 247), (100, 100), (297, 100)])
    # R1.b (423,100) right to x=700, down to D1.anode (700,247)
    polyline(img, [(423, 100), (700, 100), (700, 247)])
    if not dangling:
        # D1.cathode (700,353) down to y=500, left to x=100, up to V1.neg (100,353)
        polyline(img, [(700, 353), (700, 500), (100, 500), (100, 353)])
    else:
        polyline(img, [(700, 500), (100, 500), (100, 353)])  # D1.cathode not reached
    if spur:
        line(img, (400, 500), (400, 505), 2)  # tiny tick below the bottom wire
    return img.astype(bool), [v1, r1, d1]


def as_sets(groups):
    return {frozenset(g) for g in groups}


def test_simple_loop() -> None:
    ink, comps = loop_circuit()
    res = trace_wires(ink, comps)
    assert as_sets(res.groups) == {
        frozenset({"V1.pos", "R1.a"}),
        frozenset({"R1.b", "D1.anode"}),
        frozenset({"D1.cathode", "V1.neg"}),
    }
    assert res.ambiguities == [] and res.unattached == []


def test_gap_is_bridged() -> None:
    ink, comps = loop_circuit(gap=True)
    res = trace_wires(ink, comps)
    assert frozenset({"V1.pos", "R1.a"}) in as_sets(res.groups)
    assert res.debug["bridges"]


def test_spur_ignored() -> None:
    ink, comps = loop_circuit(spur=True)
    res = trace_wires(ink, comps)
    assert frozenset({"D1.cathode", "V1.neg"}) in as_sets(res.groups)


def test_dangling_terminal_becomes_ambiguity() -> None:
    ink, comps = loop_circuit(dangling=True)
    res = trace_wires(ink, comps)
    assert res.unattached == ["D1.cathode"]
    kinds = {a.kind for a in res.ambiguities}
    assert kinds == {"dangling_wire"}
    assert any(a.terminals == ["D1.cathode"] for a in res.ambiguities)


def crossing(dot: bool):
    """Two horizontal-ish/vertical wires crossing at (400, 300)."""
    img = canvas()
    ra = comp("R1", "resistor", (100, 280, 180, 320))
    rb = comp("R2", "resistor", (620, 280, 700, 320))
    rc = comp("R3", "resistor", (380, 60, 420, 140), axis="v")
    rd = comp("R4", "resistor", (380, 460, 420, 540), axis="v")
    for c in (ra, rb, rc, rd):
        draw_box(img, c)
    line(img, (183, 300), (617, 300))  # R1.b -- R2.a
    line(img, (400, 143), (400, 457))  # R3.b -- R4.a
    if dot:
        cv2.circle(img, (400, 300), 9, 1, -1)
    return img.astype(bool), [ra, rb, rc, rd]


def test_x_crossing_without_dot_is_crossover() -> None:
    ink, comps = crossing(dot=False)
    res = trace_wires(ink, comps)
    sets = as_sets(res.groups)
    assert frozenset({"R1.b", "R2.a"}) in sets
    assert frozenset({"R3.b", "R4.a"}) in sets
    assert res.debug["junctions"][0]["decision"] == "crossover"


def test_x_crossing_with_dot_is_junction() -> None:
    ink, comps = crossing(dot=True)
    res = trace_wires(ink, comps)
    assert frozenset({"R1.b", "R2.a", "R3.b", "R4.a"}) in as_sets(res.groups)


def test_detected_junction_component_forces_connection() -> None:
    ink, comps = crossing(dot=False)
    comps.append(Component(id="J1", kind="junction", bbox=(394, 294, 406, 306)))
    res = trace_wires(ink, comps)
    assert frozenset({"R1.b", "R2.a", "R3.b", "R4.a"}) in as_sets(res.groups)


def test_t_junction_connected() -> None:
    img = canvas()
    ra = comp("R1", "resistor", (100, 280, 180, 320))
    rb = comp("R2", "resistor", (620, 280, 700, 320))
    rc = comp("R3", "resistor", (380, 460, 420, 540), axis="v")
    for c in (ra, rb, rc):
        draw_box(img, c)
    line(img, (183, 300), (617, 300))
    line(img, (400, 300), (400, 457))
    res = trace_wires(img.astype(bool), [ra, rb, rc])
    assert frozenset({"R1.b", "R2.a", "R3.a"}) in as_sets(res.groups)


def test_pairing_and_fill_helpers() -> None:
    # dirs: right, left, up, down -> pairs (0,1), (2,3)
    assert sorted(map(sorted, _pairing([(1, 0), (-1, 0), (0, -1), (0, 1)]))) == [[0, 1], [2, 3]]
    img = np.zeros((50, 50), bool)
    cv2.circle(img.view(np.uint8), (25, 25), 8, 1, -1)
    assert fill_ratio(img, (25.0, 25.0), 7) > 0.9
    sw = 5.0
    assert blob_ratio(img, (25.0, 25.0), 12, sw) > 2.2
    thin = np.zeros((50, 50), bool)
    cv2.line(thin.view(np.uint8), (0, 25), (49, 25), 1, 5)
    assert blob_ratio(thin, (25.0, 25.0), 12, sw) < 2.0
