"""Remove printed ruling / grid lines from the ink before wire tracing (B7 step 2).

Idea (no colour rule): a wire lives among the components. A long straight stroke that runs well
past the whole drawing cannot be a wire, so it is printed paper line. We find long straight
strokes with a Hough transform on the skeleton, keep those that leave the drawing region, and
erase a thin band along them. Where a perpendicular stroke crosses the band (ink on both sides),
the band pixels are put back so the wire stays whole.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from skimage.morphology import skeletonize

BoolImg = npt.NDArray[np.bool_]


def _inside_len(
    p: tuple[float, float], q: tuple[float, float], roi: tuple[float, float, float, float]
) -> float:
    """Length of the part of segment pq inside the rectangle roi."""
    x1, y1, x2, y2 = roi
    n = max(int(math.dist(p, q)), 1)
    xs = np.linspace(p[0], q[0], n + 1)
    ys = np.linspace(p[1], q[1], n + 1)
    inside = (xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)
    return float(inside.sum()) * math.dist(p, q) / (n + 1)


def find_ruling(
    ink: BoolImg,
    boxes: list[tuple[float, float, float, float]],
    cfg: dict[str, Any],
) -> list[tuple[float, float, float, float]]:
    """Long straight strokes that run far outside the drawing region and reach the photo edge."""
    if not boxes:
        return []
    h, w = ink.shape
    skel = skeletonize(ink).astype(np.uint8) * 255  # type: ignore[no-untyped-call]
    min_len = int(float(cfg["min_len_frac"]) * max(h, w))
    lines = cv2.HoughLinesP(
        skel,
        1,
        math.radians(0.2),
        threshold=int(min_len * 0.6),
        minLineLength=min_len,
        maxLineGap=int(cfg["max_gap_px"]),
    )
    if lines is None:
        return []
    xs1 = min(b[0] for b in boxes)
    ys1 = min(b[1] for b in boxes)
    xs2 = max(b[2] for b in boxes)
    ys2 = max(b[3] for b in boxes)
    m = float(cfg["roi_margin_px"])
    roi = (xs1 - m, ys1 - m, xs2 + m, ys2 + m)
    out = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        total = math.dist((x1, y1), (x2, y2))
        outside = total - _inside_len((x1, y1), (x2, y2), roi)
        edge = float(cfg["border_frac"]) * max(h, w)
        reaches = any(min(x, y, w - 1 - x, h - 1 - y) <= edge for x, y in ((x1, y1), (x2, y2)))
        # paper lines run out to the photo edge; a wire loop ends at its own corner
        if reaches and outside >= float(cfg["outside_px"]):
            out.append((float(x1), float(y1), float(x2), float(y2)))
    return out


def remove_ruling(
    ink: BoolImg,
    boxes: list[tuple[float, float, float, float]],
    cfg: dict[str, Any],
) -> tuple[BoolImg, int]:
    """Erase a band along each ruling line, keep pixels where a stroke crosses it."""
    lines = find_ruling(ink, boxes, cfg)
    if not lines:
        return ink, 0
    band_w = int(cfg["band_px"])
    out = ink.copy()
    u = ink.astype(np.uint8)
    dt = cv2.distanceTransform(u, cv2.DIST_L2, 3)
    xs1 = min(b[0] for b in boxes)
    ys1 = min(b[1] for b in boxes)
    xs2 = max(b[2] for b in boxes)
    ys2 = max(b[3] for b in boxes)
    m = float(cfg["roi_margin_px"])
    outside_roi = np.ones(ink.shape, bool)
    outside_roi[max(int(ys1 - m), 0) : int(ys2 + m), max(int(xs1 - m), 0) : int(xs2 + m)] = False
    for x1, y1, x2, y2 in lines:
        # extend the line to the image border: Hough segments stop at the crossings
        dx, dy = x2 - x1, y2 - y1
        n = math.hypot(dx, dy) or 1.0
        ux, uy = dx / n, dy / n
        big = max(ink.shape)
        p = (int(x1 - ux * big), int(y1 - uy * big))
        q = (int(x2 + ux * big), int(y2 + uy * big))
        band = np.zeros(ink.shape, np.uint8)
        cv2.line(band, p, q, 1, band_w)
        off = band_w + 2
        nx, ny = -uy, ux
        sh = []
        for s in (1, -1):
            mat = np.array([[1, 0, s * nx * off], [0, 1, s * ny * off]], dtype=np.float64)
            sh.append(cv2.warpAffine(u, mat, (ink.shape[1], ink.shape[0]), flags=cv2.INTER_NEAREST))
        crossing = (sh[0] > 0) & (sh[1] > 0)
        crossing = cv2.dilate(crossing.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # how thick the paper line is: from its ink outside the drawing region
        pure = (band > 0) & ink & outside_roi
        if pure.sum() < 30:
            continue
        t_line = float(np.median(dt[pure]))
        # keep anything clearly thicker than the line (pen laid along the ruling)
        thin = dt <= float(cfg["thick_ratio"]) * t_line + 0.5
        erase = (band > 0) & ~crossing & thin
        out &= ~erase
    return out, len(lines)


def remove_dashes(ink: BoolImg, cfg: dict[str, Any]) -> tuple[BoolImg, int]:
    """On paper whose printed grid binarises as thousands of thin dashes, drop those dashes.

    A dash is a connected piece of ink that is thin everywhere. Pen strokes have some thick
    part, so a whole stroke survives, however faint its thinner stretches. Only runs when there
    are so many thin pieces that the page must be a printed grid (plain paper has a few).
    """
    u = ink.astype(np.uint8)
    n, lab = cv2.connectedComponents(u)
    dt = cv2.distanceTransform(u, cv2.DIST_L2, 3)
    peak = np.zeros(n, np.float32)
    np.maximum.at(peak, np.asarray(lab.ravel(), dtype=np.int64), dt.ravel())
    thin = peak <= float(cfg["thin_dt"])
    thin[0] = False  # background
    count = int(thin.sum())
    if count < int(cfg["min_thin_pieces"]):
        return ink, 0
    return ink & ~thin[lab], count
