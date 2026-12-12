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


# ---- B4a / B4b: detected crossover boxes and bridges through components


def hump_crossing(hump: bool = True, rx: int = 30, ry: int = 28):
    """R1 -- V1 on one wire at y=300, V2 -- R2 on another at x=400; the horizontal one hops over."""
    img = canvas()
    v1 = comp("V1", "battery", (60, 280, 100, 320), roles=("pos", "neg"))
    r1 = comp("R1", "resistor", (700, 280, 740, 320))
    v2 = comp("V2", "battery", (380, 60, 420, 100), roles=("pos", "neg"), axis="v")
    r2 = comp("R2", "resistor", (380, 500, 420, 540), axis="v")
    for c in (v1, r1, v2, r2):
        draw_box(img, c)
    line(img, (400, 103), (400, 497))  # vertical wire V2.neg -> R2.a
    line(img, (103, 300), (400 - rx, 300))  # horizontal wire, left half
    line(img, (400 + rx, 300), (697, 300))  # right half
    if hump:
        cv2.ellipse(img, (400, 300), (rx, ry), 0, 180, 360, 1, 3)  # hump over the vertical wire
    else:
        line(img, (400 - rx, 300), (400 + rx, 300))  # plain crossing
    box = (400.0 - rx - 8, 300.0 - ry - 10, 400.0 + rx + 8, 312.0)
    return img.astype(bool), [v1, r1, v2, r2], box


def test_hump_crossover_box_keeps_the_nets_apart() -> None:
    ink, comps, box = hump_crossing()
    res = trace_wires(ink, comps, crossovers=[box])
    nets = as_sets(res.groups)
    assert frozenset({"V1.neg", "R1.a"}) in nets  # left and right halves joined through the hump
    assert frozenset({"V2.neg", "R2.a"}) in nets  # vertical wire not shorted into it
    assert not [a for a in res.ambiguities if a.kind == "junction_vs_crossover"]
    assert res.debug["crossovers"][0]["decision"] == "paired"


def test_tight_hump_shorts_the_nets_without_the_box_and_not_with_it() -> None:
    """A 10 px wide hump merges with the vertical wire into one blob: the old tracer joined all
    four terminals. The detected crossover box fixes it (docs/research/wires-vs-related-work.md)."""
    ink, comps, box = hump_crossing(rx=5, ry=10)
    old = as_sets(trace_wires(ink, comps).groups)
    assert frozenset({"V1.neg", "R1.a", "V2.neg", "R2.a"}) in old  # the bug being fixed
    new = as_sets(trace_wires(ink, comps, crossovers=[box]).groups)
    assert new == {frozenset({"V1.neg", "R1.a"}), frozenset({"V2.neg", "R2.a"})}


def test_plain_crossover_box_pairs_straight_through() -> None:
    ink, comps, box = hump_crossing(hump=False)
    res = trace_wires(ink, comps, crossovers=[box])
    nets = as_sets(res.groups)
    assert frozenset({"V1.neg", "R1.a"}) in nets and frozenset({"V2.neg", "R2.a"}) in nets


def test_dot_inside_crossover_box_asks_instead_of_guessing() -> None:
    ink, comps, box = hump_crossing(hump=False)
    ink = ink.copy()
    cv2.circle(ink.view(np.uint8), (400, 300), 9, 1, -1)  # a drawn dot at the crossing
    dot = Component(id="J1", kind="junction", bbox=(392.0, 292.0, 408.0, 308.0))
    res = trace_wires(ink, [*comps, dot], crossovers=[box])
    assert res.debug["crossovers"][0]["decision"] == "ambiguous"
    asks = [a for a in res.ambiguities if a.kind == "junction_vs_crossover"]
    assert len(asks) == 1 and set(asks[0].terminals) == {"V1.neg", "R1.a", "V2.neg", "R2.a"}
    assert as_sets(res.groups) >= {frozenset({"V1.neg", "R1.a"}), frozenset({"V2.neg", "R2.a"})}


def test_crossover_box_with_no_clear_stubs_changes_nothing() -> None:
    ink, comps, _ = hump_crossing(hump=False)
    far = (600.0, 450.0, 660.0, 480.0)  # a box on empty paper
    res = trace_wires(ink, comps, crossovers=[far])
    assert res.debug["crossovers"][0]["decision"] == "skipped"


def test_bridge_never_runs_through_a_component_box() -> None:
    from app.perception.wires import segment_hits_box

    assert segment_hits_box((0, 5), (20, 5), (8, 0, 12, 10))
    assert not segment_hits_box((0, 20), (20, 20), (8, 0, 12, 10))
    assert not segment_hits_box((0, 5), (6, 5), (8, 0, 12, 10))  # stops short
    img = canvas()
    a = comp("R1", "resistor", (300, 280, 340, 320))  # a resistor sitting between two wire ends
    b = comp("R2", "resistor", (100, 50, 140, 90))
    draw_box(img, a)
    draw_box(img, b)
    line(img, (200, 300), (292, 300))  # wire ending just left of R1's masked box ...
    line(img, (350, 300), (500, 300))  # ... and a different wire starting just right of it
    res = trace_wires(img.astype(bool), [a, b])
    # the two wire pieces are 58 px apart (> gap_px) so they are not bridged either way; what
    # matters is that no bridge was recorded across the resistor
    assert not res.debug["bridges"]


def _two_parts() -> tuple[Component, Component]:
    return (
        comp("R1", "resistor", (100, 80, 200, 120)),
        comp("R2", "resistor", (500, 180, 600, 220)),
    )


def test_stroke_ending_beside_a_wire_at_any_angle_joins_it() -> None:
    """A stroke that runs down and stops 7 px beside another wire is a connection.

    Its end points along the wire, not at it, so only the near-touch rule can join them.
    """
    img = canvas()
    r1, r2 = _two_parts()
    for c in (r1, r2):
        draw_box(img, c)
    line(img, (203, 100), (350, 100))
    line(img, (350, 100), (350, 196))  # vertical wire from R1.b, ends level with the stroke
    polyline(img, [(497, 200), (358, 160), (358, 200)])  # R2.a, ends beside the wire heading down
    res = trace_wires(img.astype(bool), [r1, r2])
    assert frozenset({"R1.b", "R2.a"}) in as_sets(res.groups)


def test_stroke_ending_far_from_a_wire_is_not_joined() -> None:
    img = canvas()
    r1, r2 = _two_parts()
    for c in (r1, r2):
        draw_box(img, c)
    line(img, (203, 100), (350, 100))
    line(img, (350, 100), (350, 196))
    polyline(img, [(497, 200), (380, 160), (380, 200)])  # ends 30 px away
    res = trace_wires(img.astype(bool), [r1, r2])
    assert frozenset({"R1.b", "R2.a"}) not in as_sets(res.groups)


def _stacked() -> tuple[Component, Component]:
    return (
        comp("R1", "resistor", (300, 100, 340, 200), axis="v"),
        comp("R2", "resistor", (300, 400, 340, 500), axis="v"),
    )


def test_wire_leaving_a_symbol_at_its_corner_still_attaches() -> None:
    """The terminal guess is the middle of the box edge; the wire leaves 16 px to the side."""
    img = canvas()
    r1, r2 = _stacked()
    for c in (r1, r2):
        draw_box(img, c)
    polyline(img, [(336, 198), (336, 350), (320, 350), (320, 397)])
    res = trace_wires(img.astype(bool), [r1, r2])
    assert frozenset({"R1.b", "R2.a"}) in as_sets(res.groups)
    assert "R1.b" not in res.unattached


def test_strip_attach_refuses_when_two_different_wires_are_equally_near() -> None:
    img = canvas()
    r1, r2 = _stacked()
    for c in (r1, r2):
        draw_box(img, c)
    line(img, (303, 198), (303, 300))  # two separate wires leave the same edge, one on each
    line(img, (337, 198), (337, 300))  # side of the terminal and equally far from it
    res = trace_wires(img.astype(bool), [r1, r2])
    assert "R1.b" in res.unattached


def test_wire_beyond_the_strip_does_not_attach() -> None:
    img = canvas()
    r1, r2 = _stacked()
    for c in (r1, r2):
        draw_box(img, c)
    polyline(img, [(380, 205), (380, 350), (320, 350), (320, 397)])  # beside the box, not below it
    res = trace_wires(img.astype(bool), [r1, r2])
    assert "R1.b" in res.unattached


def test_a_crumb_beside_the_wire_does_not_stop_strip_attach() -> None:
    img = canvas()
    r1, r2 = _stacked()
    for c in (r1, r2):
        draw_box(img, c)
    polyline(img, [(336, 198), (336, 350), (320, 350), (320, 397)])
    line(
        img, (300, 204), (304, 204), t=1
    )  # a 5 px paper dash, as far from the terminal as the wire
    res = trace_wires(img.astype(bool), [r1, r2])
    assert frozenset({"R1.b", "R2.a"}) in as_sets(res.groups)
