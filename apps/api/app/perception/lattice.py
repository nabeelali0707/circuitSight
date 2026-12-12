"""Paper-line lattice estimate: is there ruled or grid paper under the drawing, and where?

Step 1 of the B7 plan (docs/research/b7-paper-lattice.md). It only *measures*: it never removes
ink. A later stage may use the result as a soft "a printed line is probably here" hint.

Method: take darkness against a local paper estimate, rotate by a few small angles, and look at
the row (and column) profile. A printed line spans most of the page, so the *median* darkness
along a row is raised on a line and not on a pen wire. The profile of a ruled page is periodic;
its autocorrelation peak gives the spacing, a comb fit gives the phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]

WORK_WIDTH = 1000
ANGLES = tuple(np.arange(-6.0, 6.01, 1.5))
MIN_LAG, MAX_LAG = 10, 110
PEN_LEVEL = 0.3  # darkness above this is pen, not paper line


@dataclass
class Family:
    """One family of parallel printed lines."""

    axis: str  # "rows" (horizontal lines) or "cols" (vertical lines)
    angle: float  # page tilt in degrees
    spacing: float  # px at WORK_WIDTH
    phase: float
    strength: float  # spectral peak over median band power (1 = noise)


@dataclass
class Lattice:
    kind: str  # "plain" | "ruled" | "grid"
    families: list[Family] = field(default_factory=list)
    rows_strength: float = 0.0
    cols_strength: float = 0.0


def darkness(gray: npt.NDArray[np.uint8]) -> F32:
    """How much darker each pixel is than the local paper, 0..1."""
    scale = WORK_WIDTH / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bg = cv2.dilate(small, np.ones((15, 15), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), 20)
    d = (bg.astype(np.float32) - small.astype(np.float32)) / 255.0
    return np.asarray(np.clip(d, 0.0, 1.0), dtype=np.float32)


def thin_lines(d: F32) -> F32:
    """Keep only thin horizontal structure: darkness blurred a little minus darkness blurred a lot,
    across the rows. Large shadows cancel out; a 1-3 px printed line survives."""
    k1 = cv2.getGaussianKernel(9, 1.0)
    k2 = cv2.getGaussianKernel(31, 5.0)
    one = np.ones((1, 1), np.float32)
    fine = cv2.sepFilter2D(d, -1, one, k1.astype(np.float32))
    coarse = cv2.sepFilter2D(d, -1, one, k2.astype(np.float32))
    return np.asarray(np.clip(fine - coarse, 0.0, None), dtype=np.float32)


def _profile(d: F32, pen: npt.NDArray[np.bool_]) -> F32:
    """Row profile of faint darkness, ignoring pixels near dark pen strokes (so wires and symbols
    do not count). Rows that are mostly pen are filled from their neighbours."""
    w = d.shape[1]
    lo, hi = int(0.05 * w), int(0.95 * w)
    valid = ~pen[:, lo:hi]
    core = np.where(valid, d[:, lo:hi], 0.0)
    cnt = valid.sum(axis=1)
    p = np.where(cnt > 0.3 * (hi - lo), core.sum(axis=1) / np.maximum(cnt, 1), np.nan).astype(
        np.float32
    )
    ok = ~np.isnan(p)
    if ok.sum() < 0.5 * len(p):
        return np.zeros_like(p)
    idx = np.arange(len(p))
    p = np.interp(idx, idx[ok], p[ok]).astype(np.float32)
    trend = cv2.GaussianBlur(p.reshape(-1, 1), (0, 0), 12).ravel()
    p = p - trend
    sd = float(p.std())
    return p / sd if sd > 1e-6 else p * 0.0


def _periodicity(p: F32) -> tuple[float, float, float]:
    """(prominence, spacing, phase) of the strongest period in a detrended profile.

    Prominence is the spectral peak over the median power of the band, so a profile that is just
    noisy scores near 1 and a printed ruling scores high (dozens).
    """
    n = len(p)
    if n < 3 * MIN_LAG:
        return 0.0, 0.0, 0.0
    pad = 8 * n
    spec = np.abs(np.fft.rfft(p * np.hanning(n), n=pad)) ** 2
    freq = np.fft.rfftfreq(pad)  # cycles per pixel
    band = (freq >= 1.0 / min(MAX_LAG, n // 3)) & (freq <= 1.0 / MIN_LAG)
    if not band.any():
        return 0.0, 0.0, 0.0
    sb = spec[band]
    k = int(np.argmax(sb))
    prominence = float(sb[k] / max(float(np.median(sb)), 1e-12))
    spacing = float(1.0 / freq[band][k])
    phases = np.arange(0.0, spacing, 0.5)
    pts = np.arange(0.0, n, spacing)
    comb = [float(p[np.clip(np.round(pts + ph).astype(int), 0, n - 1)].mean()) for ph in phases]
    phase = float(phases[int(np.argmax(comb))]) if comb else 0.0
    return prominence, spacing, phase


STRIPS = 4


def _best_family(base: F32, pen_base: npt.NDArray[np.uint8], axis: str) -> Family:
    best = Family(axis, 0.0, 0.0, 0.0, 0.0)
    for ang in ANGLES:
        m = cv2.getRotationMatrix2D((base.shape[1] / 2, base.shape[0] / 2), float(ang), 1.0)
        size = (base.shape[1], base.shape[0])
        rot = cv2.warpAffine(base, m, size, flags=cv2.INTER_LINEAR)
        pen_rot = cv2.warpAffine(pen_base, m, size, flags=cv2.INTER_NEAREST) > 0
        sc, sp, ph = _periodicity(_profile(np.asarray(rot, dtype=np.float32), pen_rot))
        if sc > best.strength:
            best = Family(axis, float(ang), sp, ph, sc)
    return best


def estimate(gray: npt.NDArray[np.uint8], thresh: float = 22.0) -> Lattice:
    """Detect ruled / grid paper in a gray photo (uint8).

    Each axis is scored on vertical (for rows) or horizontal (for cols) strips of the page, so
    lines that fan out under perspective do not smear; the median over strips is the strength.
    """
    d = darkness(gray)
    pen = cv2.dilate((d > PEN_LEVEL).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    fine = thin_lines(d)
    fine_t = thin_lines(d.T.copy())
    found: dict[str, Family] = {}
    for axis, base_all, pen_all in (("rows", fine, pen), ("cols", fine_t, pen.T)):
        w = base_all.shape[1]
        fams = []
        for i in range(STRIPS):
            x0, x1 = i * w // STRIPS, (i + 1) * w // STRIPS
            fams.append(
                _best_family(
                    np.ascontiguousarray(base_all[:, x0:x1]),
                    np.ascontiguousarray(pen_all[:, x0:x1].astype(np.uint8)),
                    axis,
                )
            )
        fams.sort(key=lambda f: f.strength)
        mid = fams[len(fams) // 2]  # median strip
        found[axis] = Family(axis, mid.angle, mid.spacing, mid.phase, mid.strength)
    rs, cs = found["rows"].strength, found["cols"].strength
    on = [f for f in found.values() if f.strength >= thresh]
    kind = "grid" if len(on) == 2 else "ruled" if len(on) == 1 else "plain"
    return Lattice(kind=kind, families=on, rows_strength=rs, cols_strength=cs)
