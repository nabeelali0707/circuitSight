"""Axis, terminal snapping and geometry polarity votes on synthetic symbols (docs/05 §3)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from app.perception.polarity import (
    Vote,
    assign_terminals,
    battery_vote,
    choose_axis,
    decide,
    diode_vote,
    normalized_crop,
)
from app.schemas import Component

H, W = 400, 600


def blank() -> np.ndarray:
    return np.zeros((H, W), np.uint8)


def draw_diode(img: np.ndarray, cx: int, cy: int, cathode: str, axis: str = "h") -> tuple:
    """Triangle + bar, with lead wires. Returns the bbox of the symbol body."""
    s = 30
    if axis == "h":
        tip_x = cx + s if cathode == "right" else cx - s
        base_x = cx - s if cathode == "right" else cx + s
        tri = np.array([[base_x, cy - s], [base_x, cy + s], [tip_x, cy]], np.int32)
        cv2.polylines(img, [tri], True, 1, 3)
        cv2.line(img, (tip_x, cy - s), (tip_x, cy + s), 1, 3)
        cv2.line(img, (cx - s - 80, cy), (cx - s, cy), 1, 3)
        cv2.line(img, (cx + s, cy), (cx + s + 80, cy), 1, 3)
        return (cx - s - 4, cy - s - 4, cx + s + 4, cy + s + 4)
    tip_y = cy + s if cathode == "right" else cy - s  # "right" = second terminal = bottom
    base_y = cy - s if cathode == "right" else cy + s
    tri = np.array([[cx - s, base_y], [cx + s, base_y], [cx, tip_y]], np.int32)
    cv2.polylines(img, [tri], True, 1, 3)
    cv2.line(img, (cx - s, tip_y), (cx + s, tip_y), 1, 3)
    cv2.line(img, (cx, cy - s - 80), (cx, cy - s), 1, 3)
    cv2.line(img, (cx, cy + s), (cx, cy + s + 80), 1, 3)
    return (cx - s - 4, cy - s - 4, cx + s + 4, cy + s + 4)


def draw_battery(img: np.ndarray, cx: int, cy: int, neg: str) -> tuple:
    long_h, short_h = 40, 18
    lx, sx = (cx - 8, cx + 8) if neg == "right" else (cx + 8, cx - 8)
    cv2.line(img, (lx, cy - long_h), (lx, cy + long_h), 1, 3)
    cv2.line(img, (sx, cy - short_h), (sx, cy + short_h), 1, 5)
    cv2.line(img, (cx - 90, cy), (min(lx, sx), cy), 1, 3)
    cv2.line(img, (max(lx, sx), cy), (cx + 90, cy), 1, 3)
    return (cx - 20, cy - long_h - 4, cx + 20, cy + long_h + 4)


@pytest.mark.parametrize("cathode", ["left", "right"])
def test_diode_vote_horizontal(cathode: str) -> None:
    img = blank()
    bbox = draw_diode(img, 300, 200, cathode)
    ink = img.astype(bool)
    assert choose_axis(ink, bbox, 12) == "horizontal"
    v = diode_vote(normalized_crop(ink, bbox, "horizontal"))
    assert v.cathode_side == cathode and v.confidence >= 0.9


@pytest.mark.parametrize("cathode", ["left", "right"])
def test_diode_vote_vertical(cathode: str) -> None:
    img = blank()
    bbox = draw_diode(img, 300, 200, cathode, axis="v")
    ink = img.astype(bool)
    assert choose_axis(ink, bbox, 12) == "vertical"
    v = diode_vote(normalized_crop(ink, bbox, "vertical"))
    assert v.cathode_side == cathode


@pytest.mark.parametrize("neg", ["left", "right"])
def test_battery_vote(neg: str) -> None:
    img = blank()
    bbox = draw_battery(img, 300, 200, neg)
    v = battery_vote(normalized_crop(img.astype(bool), bbox, "horizontal"))
    assert v.cathode_side == neg and v.confidence >= 0.9


def test_decide_rules() -> None:
    g = Vote("geometry", "right", 0.95)
    assert decide([g], 0.8, 0.9) == ("right", 0.95)
    assert decide([Vote("geometry", "right", 0.7)], 0.8, 0.9)[0] == "unsure"
    a, b = Vote("vlm_a", "right", 0.9), Vote("vlm_b", "right", 0.85)
    assert decide([Vote("geometry", "unsure", 0.0), a, b], 0.8, 0.9)[0] == "right"
    # mirrored crop disagreed -> position bias -> unsure even if geometry is confident
    assert decide([g, a, Vote("vlm_b", "left", 0.9)], 0.8, 0.9)[0] == "unsure"
    # 2 vs 1 is not accepted
    assert (
        decide([Vote("geometry", "left", 0.9), a, Vote("vlm_b", "unsure", 0.2)], 0.8, 0.9)[0]
        == "unsure"
    )


def test_assign_terminals_roles_and_ambiguity() -> None:
    img = blank()
    d_box = draw_diode(img, 150, 120, "left")  # cathode on the left
    r_box = (380, 300, 470, 330)
    cv2.rectangle(img, (390, 305), (460, 325), 1, 2)
    cv2.line(img, (330, 315), (390, 315), 1, 3)
    cv2.line(img, (460, 315), (540, 315), 1, 3)
    s_box = (420, 60, 480, 140)  # dc_source: geometry can't tell -> ambiguity
    cv2.circle(img, (450, 100), 30, 1, 3)
    cv2.line(img, (450, 20), (450, 70), 1, 3)
    cv2.line(img, (450, 130), (450, 190), 1, 3)
    g_box = (100, 300, 140, 340)
    cv2.line(img, (120, 260), (120, 310), 1, 3)
    for i, half in enumerate((18, 12, 6)):
        cv2.line(img, (120 - half, 310 + 10 * i), (120 + half, 310 + 10 * i), 1, 3)

    comps = [
        Component(id="D1", kind="led", bbox=d_box),
        Component(id="R1", kind="resistor", bbox=r_box),
        Component(id="V1", kind="dc_source", bbox=s_box),
        Component(id="GND1", kind="ground", bbox=g_box),
    ]
    res = assign_terminals(comps, img.astype(bool))
    by = {c.id: c for c in res.components}

    d1 = by["D1"]
    cath, anode = d1.terminal("cathode"), d1.terminal("anode")
    assert cath is not None and anode is not None and cath.xy[0] < anode.xy[0]
    assert d1.polarity == "a_to_b" and d1.axis == "horizontal"

    r1 = by["R1"]
    a, b = r1.terminal("a"), r1.terminal("b")
    assert a is not None and b is not None and a.xy[0] < 390 < 460 < b.xy[0]

    assert by["V1"].axis == "vertical" and by["V1"].polarity == "unknown"
    assert [x.component for x in res.ambiguities] == ["V1"]
    assert res.ambiguities[0].options == ["as_detected", "reversed"]
    assert "couldn't" in res.ambiguities[0].question  # blame the ink, not the student

    gnd = by["GND1"].terminal("gnd")
    assert gnd is not None and gnd.xy[1] < 300  # stem on top


def test_vlm_voter_mirroring() -> None:
    img = blank()
    bbox = draw_diode(img, 300, 200, "right")
    rgb = np.repeat((255 - img * 255)[..., None], 3, axis=2).astype(np.uint8)
    calls: list[np.ndarray] = []

    def biased_voter(crop: np.ndarray, kind: str):  # always says "right": position bias
        calls.append(crop)
        return "right", 0.95

    comps = [Component(id="D1", kind="diode", bbox=bbox)]
    res = assign_terminals(comps, img.astype(bool), rgb=rgb, voter=biased_voter)
    assert len(calls) == 2 and np.array_equal(calls[1], calls[0][:, ::-1])
    assert res.components[0].polarity == "unknown"  # A/B contradiction -> ask
    assert res.ambiguities and res.ambiguities[0].component == "D1"


def test_led_arrows_do_not_flip_vote() -> None:
    img = blank()
    bbox = draw_diode(img, 300, 200, "left")
    # emission arrows drawn above the symbol, inside a generous detector box
    for dx in (0, 14):
        cv2.arrowedLine(img, (300 + dx, 168), (318 + dx, 150), 1, 2, tipLength=0.4)
    big = (bbox[0], 140, bbox[2], bbox[3])
    v = diode_vote(normalized_crop(img.astype(bool), big, "horizontal"))
    assert v.cathode_side == "left"


def test_no_mirror_vote_calls_voter_once() -> None:
    img = blank()
    bbox = draw_diode(img, 300, 200, "right")
    rgb = np.repeat((255 - img * 255)[..., None], 3, axis=2).astype(np.uint8)
    calls: list[np.ndarray] = []

    def voter(crop: np.ndarray, kind: str):
        calls.append(crop)
        return "right", 0.95

    comps = [Component(id="D1", kind="diode", bbox=bbox)]
    res = assign_terminals(comps, img.astype(bool), rgb=rgb, voter=voter, mirror=False)
    assert len(calls) == 1
    assert res.components[0].polarity == "a_to_b"  # geometry + vote A agree
    assert [v.source for v in res.votes["D1"]] == ["geometry", "vlm_a"]
