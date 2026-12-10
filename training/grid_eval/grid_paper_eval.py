"""B2: does ruled / grid paper break the wire tracer, and does a filter fix it?

Synthetic scenes with known nets (tests/golden/test_wires.py builders) are rendered as a photo of
pen on paper: illumination gradient, noise, blur, and printed lines (none / ruled / grid, three
spacings, three contrasts, thin or thick). Each photo goes through the app's own illumination
correction and binarisation, an optional paper-line filter, and `trace_wires`. A run is a match
when its nets equal those traced from the clean drawing (which the golden tests pin to the truth).

    uv run python -m training.grid_eval.grid_paper_eval
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "api"))
sys.path.insert(0, str(ROOT))

from app.perception.preprocess import binarize, correct_illumination  # noqa: E402
from app.perception.wires import trace_wires  # noqa: E402

from tests.golden import test_wires as tw  # noqa: E402

Filter = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (ink, gray) -> ink


def scenes() -> dict[str, tuple[np.ndarray, list]]:
    out: dict[str, tuple[np.ndarray, list]] = {}
    out["loop"] = tw.loop_circuit()
    out["loop_gap"] = tw.loop_circuit(gap=True)
    out["cross_dot"] = tw.crossing(dot=True)
    out["cross_nodot"] = tw.crossing(dot=False)
    img = tw.canvas()
    ra = tw.comp("R1", "resistor", (100, 280, 180, 320))
    rb = tw.comp("R2", "resistor", (620, 280, 700, 320))
    rc = tw.comp("R3", "resistor", (380, 460, 420, 540), axis="v")
    for c in (ra, rb, rc):
        tw.draw_box(img, c)
    tw.line(img, (183, 300), (617, 300))
    tw.line(img, (400, 300), (400, 457))
    out["t_junction"] = (img.astype(bool), [ra, rb, rc])
    return out


def render(
    ink: np.ndarray,
    mode: str,
    spacing: int,
    grid_gray: int,
    grid_w: int,
    seed: int,
    pen_gray: int = 60,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = ink.shape
    paper = np.full((h, w), 232.0)
    yy, xx = np.mgrid[0:h, 0:w]
    paper *= 1 + 0.10 * ((xx / w - 0.5) * rng.uniform(-1, 1) + (yy / h - 0.5) * rng.uniform(-1, 1))
    grid = np.zeros((h, w), np.uint8)
    off = int(rng.integers(0, spacing))
    if mode in ("ruled", "grid"):
        for y in range(off, h, spacing):
            cv2.line(grid, (0, y), (w, y), 1, grid_w)
    if mode == "grid":
        for x in range(off, w, spacing):
            cv2.line(grid, (x, 0), (x, h), 1, grid_w)
    img = paper.copy()
    gl = cv2.GaussianBlur(grid.astype(np.float32), (0, 0), 0.7)
    img = img * (1 - gl) + grid_gray * gl
    pen = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 0.6)
    img = img * (1 - pen) + pen_gray * pen
    img += rng.normal(0, 1.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def f_none(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    return ink


def f_width(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Stroke-width filter (MLEE idea): keep ink around the thick cores, dilate back."""
    from skimage.morphology import skeletonize

    u = ink.astype(np.uint8)
    dt = cv2.distanceTransform(u, cv2.DIST_L2, 3)
    skel = skeletonize(ink)
    if skel.sum() < 50:
        return ink
    pen = float(np.percentile(dt[skel], 90))
    thr = max(1.2, 0.7 * pen)
    core = (dt >= thr).astype(np.uint8)
    r = int(np.ceil(pen)) + 1
    keep = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    out = ink & keep.astype(bool)
    return out if out.sum() >= 0.15 * ink.sum() else ink


def _periodic_axis(ink: np.ndarray, axis: int) -> np.ndarray | None:
    """Long straight lines at an even spacing along one axis, or None (printed ruling)."""
    h, w = ink.shape
    u = ink.astype(np.uint8)
    k = (max(40, w // 12), 1) if axis == 0 else (1, max(40, h // 12))
    op = cv2.morphologyEx(u, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
    prof = op.sum(axis=1 if axis == 0 else 0).astype(float)
    n = len(prof)
    on = prof > 0.15 * (w if axis == 0 else h)
    edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    thin = (ends - starts) <= 8  # a printed line, not a drawn box edge or a blob
    centers = ((starts + ends - 1) / 2.0)[thin]
    if len(centers) < 6:
        return None
    gaps = np.diff(centers)
    med = float(np.median(gaps))
    if not 10 <= med <= n / 4 or float(np.mean(np.abs(gaps - med) <= 0.15 * med)) < 0.8:
        return None
    return op.astype(bool)


def f_periodic(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Remove long straight lines that repeat at an even spacing (printed ruling)."""
    mask = np.zeros_like(ink)
    found = False
    for axis in (0, 1):
        m = _periodic_axis(ink, axis)
        if m is not None:
            mask |= m
            found = True
    if not found:
        return ink
    u = ink.astype(np.uint8)
    dt = cv2.distanceTransform(u, cv2.DIST_L2, 3)
    thick = dt >= 1.3  # pen strokes (half-width above the ruling's) survive where they overlap
    keep_thick = cv2.dilate(thick.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return ink & (~mask | keep_thick)


def f_dark(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Drop ink lighter than the pen: Otsu on the gray level of ink pixels when it is bimodal."""
    v = gray[ink]
    if v.size < 200:
        return ink
    t, _ = cv2.threshold(
        v.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    lo, hi = v[v <= t], v[v > t]
    if lo.size == 0 or hi.size == 0 or hi.mean() - lo.mean() < 25 or lo.size < 0.1 * v.size:
        return ink
    return ink & (gray <= t)


def pen_level_threshold(gray: np.ndarray, ink: np.ndarray, frac: float = 0.25) -> float:
    """Gray level between the pen (darkest ink) and the paper: pen + frac * (paper - pen)."""
    v = np.sort(gray[ink])
    pen = float(np.median(v[: max(1, v.size // 5)]))
    return pen + frac * (255.0 - pen)


def f_dark2(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Keep only ink as dark as the pen (pen level from the darkest fifth of the ink)."""
    if ink.sum() < 200:
        return ink
    core = ink & (gray <= pen_level_threshold(gray, ink))
    out = ink & cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return out if out.sum() >= 0.3 * ink.sum() else ink


def has_ruling(ink: np.ndarray) -> bool:
    return any(_periodic_axis(ink, a) is not None for a in (0, 1))


def f_gated_dark2(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """B2 candidate: only when periodic ruling is present, drop ink lighter than the pen."""
    return f_dark2(ink, gray) if has_ruling(ink) else ink


def _line_bands(ink: np.ndarray, axis: int) -> tuple[np.ndarray, list[tuple[int, int]]] | None:
    """Opened long-line mask and the (start, end) rows/columns of each thin evenly spaced line."""
    op = _periodic_axis(ink, axis)
    if op is None:
        return None
    h, w = ink.shape
    prof = op.sum(axis=1 if axis == 0 else 0).astype(float)
    on = prof > 0.15 * (w if axis == 0 else h)
    edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))
    return op, [(int(a), int(b)) for a, b in runs if b - a <= 8]


def f_periodic2(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Erase thin, evenly spaced printed lines; heal the notches they leave in pen strokes."""
    out = ink.copy()
    healed = False
    for axis in (0, 1):
        found = _line_bands(ink, axis)
        if found is None:
            continue
        op, bands = found
        band = np.zeros_like(ink)
        for a, b in bands:
            if axis == 0:
                band[a:b, :] = True
            else:
                band[:, a:b] = True
        out &= ~(band & op)
        thick = max((b - a for a, b in bands), default=1) + 2
        k = (1, thick) if axis == 0 else (thick, 1)
        closed = cv2.morphologyEx(
            out.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, k)
        ).astype(bool)
        out |= closed & band & ink  # refill only band pixels that were ink and now bridge pen ink
        healed = True
    return out if healed else ink


def f_periodic_width(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    return f_width(f_periodic(ink, gray), gray)


FILTERS: dict[str, Filter] = {
    "none": f_none,
    "width": f_width,
    "periodic2": f_periodic2,
    "dark2": f_dark2,
}


def nets(ink: np.ndarray, comps: list) -> tuple[set[frozenset[str]], int]:
    res = trace_wires(ink, comps)
    return {frozenset(g) for g in res.groups if len(g) > 1}, len(res.ambiguities)


def run(seeds: int, out: Path) -> None:
    sc = scenes()
    truth = {k: nets(v[0], v[1])[0] for k, v in sc.items()}
    cases = (
        [("none", 0, 0, 0, 60), ("none", 0, 0, 0, 130)]
        + [
            (m, s, g, wd, 60)
            for m, s, g, wd in itertools.product(
                ("ruled", "grid"), (22, 30, 42), (150, 185, 210), (1, 2)
            )
        ]
        + [(m, 30, 200, 1, 130) for m in ("ruled", "grid")]
    )  # pencil weight pen on printed ruling
    rows: list[dict] = []
    t0 = time.time()
    for name, (ink, comps) in sc.items():
        for mode, spacing, ggray, gw, pgray in cases:
            for seed in range(seeds):
                gray0 = render(ink, mode, spacing or 30, ggray or 200, gw or 1, seed, pgray)
                gray = correct_illumination(gray0)
                base = binarize(gray)
                for fname, f in FILTERS.items():
                    try:
                        n, amb = nets(f(base, gray), comps)
                        ok = n == truth[name]
                    except Exception as exc:  # a crash is a miss, recorded as such
                        ok, amb = False, -1
                        print("error", name, mode, fname, type(exc).__name__, exc)
                    rows.append(
                        {
                            "scene": name,
                            "mode": mode,
                            "spacing": spacing,
                            "grid_gray": ggray,
                            "grid_w": gw,
                            "pen": pgray,
                            "seed": seed,
                            "filter": fname,
                            "ok": ok,
                            "amb": amb,
                        }
                    )
        print(name, f"{time.time() - t0:.0f}s", flush=True)
    out.write_text(json.dumps(rows), encoding="utf-8")


def report(path: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    print("exact-net matches (pen gray 60 unless noted)")
    for fname in FILTERS:
        r = [x for x in rows if x["filter"] == fname]
        parts = []
        for label, sel in (
            ("plain", lambda x: x["mode"] == "none" and x["pen"] == 60),
            ("plain pencil", lambda x: x["mode"] == "none" and x["pen"] == 130),
            ("ruled", lambda x: x["mode"] == "ruled" and x["pen"] == 60),
            ("grid", lambda x: x["mode"] == "grid" and x["pen"] == 60),
            ("ruled pencil", lambda x: x["mode"] == "ruled" and x["pen"] == 130),
            ("grid pencil", lambda x: x["mode"] == "grid" and x["pen"] == 130),
        ):
            m = [x for x in r if sel(x)]
            parts.append(f"{label} {sum(x['ok'] for x in m)}/{len(m)}")
        print(f"{fname:<15}", " | ".join(parts))
    print("by grid contrast and thickness (ruled + grid, pen 60)")
    for fname in FILTERS:
        cells = []
        for gg in (150, 185, 210):
            for gw in (1, 2):
                m = [
                    x
                    for x in rows
                    if x["filter"] == fname
                    and x["grid_gray"] == gg
                    and x["grid_w"] == gw
                    and x["pen"] == 60
                    and x["mode"] != "none"
                ]
                cells.append(f"g{gg}/w{gw} {sum(x['ok'] for x in m)}/{len(m)}")
        print(f"{fname:<15}", " ".join(cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "docs" / "research" / "b2-grid-synthetic.json"))
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        run(a.seeds, Path(a.out))
    report(Path(a.out))
