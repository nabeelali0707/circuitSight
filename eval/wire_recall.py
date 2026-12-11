"""B7 step 1b: wire recall and false-ink share of the ink mask, on synthetic pen-on-paper scenes.

Pixel ground truth only exists for synthetic scenes, so this runs the B2 renderer with a realistic
thin 3 px pen at 1600 px wide (real photos: 2 to 3 px) on none/ruled/grid paper.
recall = share of true pen skeleton pixels with ink within 2 px. false = share of ink pixels
farther than 3 px from the true pen (printed lines, noise). Baseline = the shipped preprocessing.

    uv run python -m eval.wire_recall
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))
sys.path.insert(0, str(ROOT))

from app.perception.preprocess import binarize, correct_illumination  # noqa: E402

from training.grid_eval import grid_paper_eval as g  # noqa: E402


def thin(ink: np.ndarray) -> np.ndarray:
    return skeletonize(ink)


def score(ink: np.ndarray, skel: np.ndarray) -> tuple[float, float, int]:
    near_ink = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    recall = float((skel & near_ink).sum() / max(skel.sum(), 1))
    near_gt = cv2.dilate(skel.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    false = float((ink & ~near_gt).sum() / max(ink.sum(), 1))
    return recall, false, int(ink.sum())


def f_dark_all(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Soft-hint stand-in 1: keep only ink about as dark as the pen, whatever the paper."""
    if ink.sum() < 200:
        return ink
    core = ink & (gray <= g.pen_level_threshold(gray, ink))
    # no "keep at least 30% of the ink" guard here: on grid paper most ink IS printed line
    return ink & cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def f_dark_img(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Soft-hint stand-in 3: pen level from the darkest 0.3% of the whole image, not of the ink."""
    pen = float(np.percentile(gray, 0.3))
    paper = float(np.median(gray))
    keep = gray <= pen + 0.45 * (paper - pen)
    return ink & cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def f_long_pale(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Soft-hint stand-in 2: drop long straight ink runs that are paler than the pen level."""
    h, w = ink.shape
    u = ink.astype(np.uint8)
    lines = cv2.morphologyEx(
        u, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 8, 1))
    )
    lines |= cv2.morphologyEx(
        u, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 8))
    )
    if ink.sum() < 200:
        return ink
    pale = gray > g.pen_level_threshold(gray, ink)
    drop = cv2.dilate(
        (lines.astype(bool) & pale).astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    return ink & ~drop


def main() -> None:
    filters = {
        "baseline": g.f_none,
        "gated_dark": g.f_gated_dark2,
        "width": g.f_width,
        "dark_all": f_dark_all,
        "long_pale": f_long_pale,
        "dark_img": f_dark_img,
    }
    rows = []
    for (name, (img, _c)), mode, sp, gg, gw, pen_gray, seed in itertools.product(
        g.scenes().items(),
        ("none", "ruled", "grid"),
        (22, 32, 44),
        (170, 200),
        (1, 2),
        (60, 110),
        (0, 1),
    ):
        if mode == "none" and (sp != 22 or gg != 170 or gw != 1):
            continue
        big = cv2.resize(img.astype(np.uint8), (1600, 1200), interpolation=cv2.INTER_NEAREST)
        skel = thin(big > 0)  # true pen centre line at 1600 px wide
        pen = cv2.dilate(skel.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)  # 3 px pen
        photo = g.render(pen, mode, 2 * sp, gg, 2 * gw, seed, pen_gray=pen_gray)
        ink0 = binarize(correct_illumination(photo))
        for fn, f in filters.items():
            r, fa, n = score(f(ink0, photo), skel)
            rows.append(
                dict(
                    scene=name,
                    mode=mode,
                    sp=sp,
                    gg=gg,
                    gw=gw,
                    pen=pen_gray,
                    seed=seed,
                    f=fn,
                    recall=r,
                    false=fa,
                )
            )
    (ROOT / "docs" / "research" / "b7-wire-recall.json").write_text(json.dumps(rows, indent=0))
    for fn in filters:
        for mode in ("none", "ruled", "grid"):
            r = [x for x in rows if x["f"] == fn and x["mode"] == mode]
            rec = np.array([x["recall"] for x in r])
            fa = np.array([x["false"] for x in r])
            print(
                f"{fn:11s} {mode:6s} n={len(r):3d} recall mean {rec.mean():.3f} min {rec.min():.3f} p10 {np.percentile(rec, 10):.3f} | false mean {fa.mean():.3f} p90 {np.percentile(fa, 90):.3f}"  # noqa: E501
            )


if __name__ == "__main__":
    main()
