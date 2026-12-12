"""Axis, terminals and polarity for detected components (docs/05 §3).

Deterministic part (CPU):
- Axis: the pair of opposite bbox edges with the most wire ink just outside them; when no wire
  ink is found, the PCA direction of the ink inside the box, then the long side of the box.
- Terminals: the points where the axis leaves the box, snapped to the nearest ink pixel in a
  band just outside the edge. Ground has a single terminal on the side its wire comes from.
- Geometry polarity vote: diode/LED triangle taper (extent profile along the axis), battery
  longer plate = "+". DC sources and polarized capacitors get "unsure" from geometry.

The VLM crop votes (A: as drawn, B: mirrored, mapped back) are injected as a `CropVoter`; the
decision rule combines up to three votes. Polarity that is not clearly settled becomes an
`Ambiguity(kind="polarity")` for the student to confirm. Never silently pick.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from app.config import thresholds
from app.schemas import (
    DIODE_KINDS,
    KIND_ROLES,
    SOURCE_KINDS,
    Ambiguity,
    BBox,
    Component,
    ComponentKind,
    Terminal,
)

BoolImg = npt.NDArray[np.bool_]
U8 = npt.NDArray[np.uint8]
Side = Literal["left", "right", "unsure"]  # cathode / negative side in the axis-normalized crop
Axis = Literal["horizontal", "vertical"]


LEARNED_KINDS = ("led", "diode", "battery")


class LearnedLike(Protocol):
    def read(self, crop: U8) -> tuple[str, float]: ...


@dataclass(frozen=True)
class Vote:
    source: str  # "geometry" | "vlm_a" | "vlm_b" | "learned"
    cathode_side: Side
    confidence: float


class CropVoter(Protocol):
    """Reads a crop rotated so the axis is horizontal; returns the cathode/negative side."""

    def __call__(self, crop: U8, kind: str) -> tuple[Side, float]: ...


@dataclass
class PolarityResult:
    components: list[Component]
    ambiguities: list[Ambiguity] = field(default_factory=list)
    votes: dict[str, list[Vote]] = field(default_factory=dict)


# ------------------------------------------------------------------ geometry helpers


def _clip_box(bbox: BBox, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x1, y1, x2, y2 = bbox
    return (
        max(0, int(np.floor(x1))),
        max(0, int(np.floor(y1))),
        min(w, int(np.ceil(x2)) + 1),
        min(h, int(np.ceil(y2)) + 1),
    )


def _edge_bands(
    bbox: BBox, shape: tuple[int, ...], band: int
) -> dict[str, tuple[int, int, int, int]]:
    """Rectangles (x1, y1, x2, y2) just outside each bbox edge, inset along the edge."""
    h, w = shape[:2]
    x1, y1, x2, y2 = _clip_box(bbox, shape)
    ix = max(1, (x2 - x1) // 6)
    iy = max(1, (y2 - y1) // 6)
    return {
        "left": (max(0, x1 - band), y1 + iy, x1, y2 - iy),
        "right": (x2, y1 + iy, min(w, x2 + band), y2 - iy),
        "top": (x1 + ix, max(0, y1 - band), x2 - ix, y1),
        "bottom": (x1 + ix, y2, x2 - ix, min(h, y2 + band)),
    }


def _band_ink(ink: BoolImg, rect: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = rect
    if x2 <= x1 or y2 <= y1:
        return 0
    return int(ink[y1:y2, x1:x2].sum())


def pca_axis(ink: BoolImg, bbox: BBox) -> Axis | None:
    x1, y1, x2, y2 = _clip_box(bbox, ink.shape)
    ys, xs = np.nonzero(ink[y1:y2, x1:x2])
    if len(xs) < 10:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    pts -= pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(pts.T @ pts)
    if evals[1] < 1.2 * max(evals[0], 1e-9):  # no dominant direction
        return None
    vx, vy = evecs[:, 1]
    return "horizontal" if abs(vx) >= abs(vy) else "vertical"


def choose_axis(ink: BoolImg, bbox: BBox, band: int) -> Axis:
    bands = {k: _band_ink(ink, r) for k, r in _edge_bands(bbox, ink.shape, band).items()}
    horiz = min(bands["left"], bands["right"])
    vert = min(bands["top"], bands["bottom"])
    if horiz != vert and max(horiz, vert) > 0:
        return "horizontal" if horiz > vert else "vertical"
    pca = pca_axis(ink, bbox)
    if pca is not None:
        return pca
    x1, y1, x2, y2 = bbox
    return "horizontal" if (x2 - x1) >= (y2 - y1) else "vertical"


def _snap(
    ink: BoolImg, rect: tuple[int, int, int, int], target: tuple[float, float]
) -> tuple[float, float] | None:
    x1, y1, x2, y2 = rect
    if x2 <= x1 or y2 <= y1:
        return None
    ys, xs = np.nonzero(ink[y1:y2, x1:x2])
    if len(xs) == 0:
        return None
    d = (xs + x1 - target[0]) ** 2 + (ys + y1 - target[1]) ** 2
    i = int(np.argmin(d))
    return float(xs[i] + x1), float(ys[i] + y1)


def terminal_points(
    ink: BoolImg, bbox: BBox, axis: Axis, band: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """(first, second) terminal points: left/right for horizontal, top/bottom for vertical."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bands = _edge_bands(bbox, ink.shape, band)
    if axis == "horizontal":
        t0, t1 = (x1 - 3, cy), (x2 + 3, cy)
        s0, s1 = _snap(ink, bands["left"], (x1, cy)), _snap(ink, bands["right"], (x2, cy))
    else:
        t0, t1 = (cx, y1 - 3), (cx, y2 + 3)
        s0, s1 = _snap(ink, bands["top"], (cx, y1)), _snap(ink, bands["bottom"], (cx, y2))
    return (s0 or t0), (s1 or t1)


def ground_terminal(ink: BoolImg, bbox: BBox, band: int) -> tuple[float, float]:
    """The ground stem side = the edge with the most wire ink outside it (default: top)."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bands = _edge_bands(bbox, ink.shape, band)
    counts = {k: _band_ink(ink, r) for k, r in bands.items()}
    side = max(counts, key=lambda k: (counts[k], k == "top"))
    if counts[side] == 0:
        side = "top"
    target = {"left": (x1, cy), "right": (x2, cy), "top": (cx, y1), "bottom": (cx, y2)}[side]
    default = {
        "left": (x1 - 3, cy),
        "right": (x2 + 3, cy),
        "top": (cx, y1 - 3),
        "bottom": (cx, y2 + 3),
    }[side]
    return _snap(ink, bands[side], target) or default


def normalized_crop(ink: BoolImg, bbox: BBox, axis: Axis) -> BoolImg:
    """Ink inside the bbox, transposed so the axis runs left -> right (top -> left)."""
    x1, y1, x2, y2 = _clip_box(bbox, ink.shape)
    crop = ink[y1:y2, x1:x2]
    return crop.T.copy() if axis == "vertical" else crop.copy()


def normalized_rgb_crop(rgb: U8, bbox: BBox, axis: Axis, pad: float = 0.2) -> U8:
    """RGB crop padded by `pad`, rotated so the axis is horizontal (first terminal on the left)."""
    x1, y1, x2, y2 = bbox
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    cx1, cy1, cx2, cy2 = _clip_box((x1 - pw, y1 - ph, x2 + pw, y2 + ph), rgb.shape)
    crop = rgb[cy1:cy2, cx1:cx2]
    if axis == "vertical":
        crop = np.ascontiguousarray(np.transpose(crop, (1, 0, 2)))
    return np.ascontiguousarray(crop)


def _main_blob(crop: BoolImg) -> BoolImg:
    """Largest 8-connected ink component (drops LED arrows and stray marks)."""
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
    if n <= 1:
        return crop
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.asarray(lbl == k)


def extent_profile(crop: BoolImg) -> npt.NDArray[np.float64]:
    """Perpendicular ink extent (max row - min row + 1) for every column; 0 where no ink."""
    h, w = crop.shape
    rows = np.arange(h)[:, None]
    has = crop.any(axis=0)
    top = np.where(crop, rows, h).min(axis=0)
    bot = np.where(crop, rows, -1).max(axis=0)
    ext = np.where(has, bot - top + 1, 0).astype(np.float64)
    return np.asarray(ext[:w])


def _body_span(ext: npt.NDArray[np.float64]) -> tuple[int, int] | None:
    """Columns covered by the symbol body: extent clearly above a lead wire's thickness."""
    if not ext.any():
        return None
    lead = float(ext[ext > 0].min())  # a lead wire is the thinnest inked column
    thresh = max(lead * 1.8, 0.25 * float(ext.max()))
    idx = np.nonzero(ext >= thresh)[0]
    if len(idx) < 3:
        return None
    return int(idx[0]), int(idx[-1])


def diode_vote(crop: BoolImg) -> Vote:
    """Triangle tapers toward the cathode bar: extent shrinks from anode to cathode."""
    blob = _main_blob(crop)
    ext = extent_profile(blob)
    span = _body_span(ext)
    if span is None:
        return Vote("geometry", "unsure", 0.0)
    a, b = span
    n = b - a + 1
    if n < 8:
        return Vote("geometry", "unsure", 0.0)
    lo, hi = a + int(0.2 * n), a + int(0.8 * n)
    xs = np.arange(lo, hi + 1, dtype=np.float64)
    ys = ext[lo : hi + 1]
    if len(xs) < 4 or float(ys.max()) <= 0:
        return Vote("geometry", "unsure", 0.0)
    slope = float(np.polyfit(xs, ys, 1)[0])
    # relative drop of the extent across the middle 60% of the body; an ideal triangle that
    # tapers to a point drops by ~0.6 of its height there, so 0.5 already counts as certain
    rel = abs(slope) * len(xs) / float(ext.max())
    conf = float(np.clip(rel / 0.5, 0.0, 1.0))
    if rel < 0.2:
        return Vote("geometry", "unsure", conf)
    return Vote("geometry", "right" if slope < 0 else "left", conf)


def battery_vote(crop: BoolImg) -> Vote:
    """The longer outer plate is "+", so the negative side is the shorter outer plate."""
    ext = extent_profile(crop)
    if not ext.any():
        return Vote("geometry", "unsure", 0.0)
    lead = float(ext[ext > 0].min())  # a lead wire is the thinnest inked column
    plates = ext >= max(lead * 2.0, 0.2 * float(ext.max()))
    idx = np.nonzero(plates)[0]
    if len(idx) == 0:
        return Vote("geometry", "unsure", 0.0)
    # group consecutive plate columns into plate stripes
    groups = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    if len(groups) < 2:
        return Vote("geometry", "unsure", 0.0)
    first, last = float(ext[groups[0]].max()), float(ext[groups[-1]].max())
    rel = abs(first - last) / max(first, last)
    conf = float(np.clip(rel * 2.0, 0.0, 1.0))
    if rel < 0.15:
        return Vote("geometry", "unsure", conf)
    return Vote("geometry", "right" if last < first else "left", conf)


def geometry_vote(kind: str, crop: BoolImg) -> Vote:
    if kind in DIODE_KINDS:
        return diode_vote(crop)
    if kind == "battery":
        return battery_vote(crop)
    return Vote("geometry", "unsure", 0.0)  # dc_source "+" glyph / polarized cap: VLM or human


# ------------------------------------------------------------------ decision rule


def decide(
    votes: list[Vote],
    accept: float,
    geometry_only_accept: float,
    learned_accept: float = 0.9,
) -> tuple[Side, float]:
    """Combine votes (docs/05 §3.2). Returns ("unsure", c) when the evidence is not enough.

    A "learned" vote (B3, ADR-0015) decides on its own when its confidence is at least
    `learned_accept`, unless another vote that is itself accepted says the opposite: two readers
    that disagree is a question for the student, never a silent pick.
    """
    learned = next((v for v in votes if v.source == "learned"), None)
    rest = [v for v in votes if v.source != "learned"]
    base_side, base_conf = _decide_votes(rest, accept, geometry_only_accept)
    if learned is None or learned.cathode_side == "unsure" or learned.confidence < learned_accept:
        return base_side, base_conf
    if base_side != "unsure" and base_side != learned.cathode_side:
        return "unsure", 0.0
    return learned.cathode_side, learned.confidence


def _decide_votes(
    votes: list[Vote], accept: float, geometry_only_accept: float
) -> tuple[Side, float]:
    vlm = {v.source: v for v in votes if v.source.startswith("vlm")}
    a, b = vlm.get("vlm_a"), vlm.get("vlm_b")
    if (
        a is not None
        and b is not None
        and "unsure" not in (a.cathode_side, b.cathode_side)
        and a.cathode_side != b.cathode_side
    ):
        return "unsure", 0.0  # position bias: the mirrored crop flipped the answer
    decided = [v for v in votes if v.cathode_side != "unsure"]
    if not decided:
        return "unsure", 0.0
    if len(votes) == 1:  # geometry-only mode (no VLM configured)
        v = decided[0]
        return (
            (v.cathode_side, v.confidence)
            if v.confidence >= geometry_only_accept
            else (
                "unsure",
                v.confidence,
            )
        )
    for side in ("left", "right"):
        agree = [v for v in decided if v.cathode_side == side]
        against = [v for v in decided if v.cathode_side != side]
        if len(agree) >= 2 and not against:
            conf = float(np.mean([v.confidence for v in agree]))
            return (side, conf) if conf >= accept else ("unsure", conf)
    return "unsure", 0.0


# ------------------------------------------------------------------ main entry


def _question(c: Component) -> str:
    if c.kind in SOURCE_KINDS:
        return f"I couldn't read which side of {c.id} is +. Is the + side where I marked it?"
    if c.kind == "capacitor":
        return f"I couldn't read which plate of {c.id} is +. Is the + plate where I marked it?"
    return f"I couldn't tell which way {c.id} points. Is the bar (cathode) where I marked it?"


def assign_terminals(
    components: list[Component],
    ink: BoolImg,
    rgb: U8 | None = None,
    voter: CropVoter | None = None,
    mirror: bool = True,
    learned: LearnedLike | None = None,
) -> PolarityResult:
    """Fill axis, terminals and polarity for every component; collect polarity ambiguities."""
    th = thresholds()
    band = int(th["polarity_terminal_band_px"])
    accept = float(th["polarity_accept"])
    geo_accept = float(th["polarity_geometry_only_accept"])
    learned_accept = float(th.get("polarity_learned_accept", 0.9))
    impact = float(th["impact"]["polarity"])

    out: list[Component] = []
    ambiguities: list[Ambiguity] = []
    all_votes: dict[str, list[Vote]] = {}
    for c in components:
        roles = KIND_ROLES.get(c.kind, ())
        if not roles:
            out.append(c.model_copy(update={"terminals": [], "polarity": "n/a"}))
            continue
        if len(roles) == 1:
            xy = ground_terminal(ink, c.bbox, band)
            out.append(
                c.model_copy(
                    update={"terminals": [Terminal(id=f"{c.id}.{roles[0]}", role=roles[0], xy=xy)]}
                )
            )
            continue

        axis = choose_axis(ink, c.bbox, band)
        p0, p1 = terminal_points(ink, c.bbox, axis, band)
        polarized = is_polarized(c.kind, c.polarized)
        upd: dict[str, object] = {"axis": axis}
        if not polarized:
            upd["terminals"] = [
                Terminal(id=f"{c.id}.{roles[0]}", role=roles[0], xy=p0),
                Terminal(id=f"{c.id}.{roles[1]}", role=roles[1], xy=p1),
            ]
            upd["polarity"] = "n/a"
            out.append(c.model_copy(update=upd))
            continue

        votes = [geometry_vote(c.kind, normalized_crop(ink, c.bbox, axis))]
        crop = normalized_rgb_crop(rgb, c.bbox, axis) if rgb is not None else None
        if (
            learned is not None
            and crop is not None
            and (c.kind in LEARNED_KINDS or (c.kind == "capacitor" and c.polarized))
        ):
            lside, lconf = learned.read(crop)
            votes.append(Vote("learned", lside, lconf))  # type: ignore[arg-type]
        if voter is not None and crop is not None:
            side_a, conf_a = voter(crop, c.kind)
            votes.append(Vote("vlm_a", side_a, conf_a))
            if mirror:  # vote B: the mirrored crop, answer mapped back (position-bias check)
                side_b, conf_b = voter(np.ascontiguousarray(crop[:, ::-1]), c.kind)
                mapped_b: Side = {"left": "right", "right": "left"}.get(side_b, "unsure")  # type: ignore[assignment]
                votes.append(Vote("vlm_b", mapped_b, conf_b))
        all_votes[c.id] = votes
        side, conf = decide(votes, accept, geo_accept, learned_accept)

        # roles[0] is the anode / "+" side; the cathode / "-" side is roles[1]
        guess: Side = side if side != "unsure" else _best_guess(votes)
        first_role, second_role = (roles[0], roles[1]) if guess != "left" else (roles[1], roles[0])
        terms = [
            Terminal(id=f"{c.id}.{first_role}", role=first_role, xy=p0),
            Terminal(id=f"{c.id}.{second_role}", role=second_role, xy=p1),
        ]
        upd["terminals"] = terms
        upd["polarity"] = "unknown" if side == "unsure" else "a_to_b"
        upd["polarity_conf"] = round(conf, 3)
        out.append(c.model_copy(update=upd))
        if side == "unsure":
            ambiguities.append(
                Ambiguity(
                    id=f"polarity:{c.id}",
                    kind="polarity",
                    region=c.bbox,
                    question=_question(c),
                    options=["as_detected", "reversed"],
                    impact=impact,
                    component=c.id,
                    terminals=[t.id for t in terms],
                )
            )
    return PolarityResult(out, ambiguities, all_votes)


def _best_guess(votes: list[Vote]) -> Side:
    """Strongest non-unsure vote, used only to pre-fill the question the student confirms."""
    decided = [v for v in votes if v.cathode_side != "unsure"]
    if not decided:
        return "right"
    return max(decided, key=lambda v: v.confidence).cathode_side


def is_polarized(kind: ComponentKind, polarized_flag: bool) -> bool:
    return kind in DIODE_KINDS or kind in SOURCE_KINDS or polarized_flag


__all__ = [
    "CropVoter",
    "PolarityResult",
    "Vote",
    "assign_terminals",
    "battery_vote",
    "choose_axis",
    "decide",
    "diode_vote",
    "extent_profile",
    "geometry_vote",
    "ground_terminal",
    "is_polarized",
    "normalized_crop",
    "normalized_rgb_crop",
    "pca_axis",
    "terminal_points",
]
