"""Image preprocessing + quality gate (docs/05 §1).

decode (EXIF orientation applied, EXIF dropped) -> resize -> page detect + warp ->
illumination correction (divide by background, CLAHE) -> Sauvola binarization -> quality metrics.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps
from skimage.filters import threshold_sauvola

from app.config import thresholds
from app.perception.netlist import PerceptionError

with contextlib.suppress(ImportError):  # optional extra "heic": iPhone photos
    from pillow_heif import register_heif_opener

    register_heif_opener()

U8 = npt.NDArray[np.uint8]
F64 = npt.NDArray[np.float64]


@dataclass
class Preprocessed:
    rgb: U8  # warped (or full-frame) RGB image
    gray: U8  # illumination-corrected grayscale
    ink: npt.NDArray[np.bool_]  # True = ink
    homography: F64  # maps original (resized) pixels -> warped pixels
    quality: dict[str, Any]


def decode_image(data: bytes, max_side: int | None = None) -> U8:
    """Decode bytes, apply EXIF orientation, drop all metadata, return RGB uint8."""
    try:
        opened = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:  # PIL raises many types for corrupt input
        raise PerceptionError(f"cannot decode image: {type(exc).__name__}") from exc
    arr = np.asarray(img, dtype=np.uint8).copy()  # fresh array: no metadata survives
    side = max_side or int(thresholds()["quality"]["max_side_px"])
    h, w = arr.shape[:2]
    scale = side / max(h, w)
    if scale < 1.0:
        arr = np.asarray(
            cv2.resize(arr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
    return arr


def strip_exif_jpeg(data: bytes) -> bytes:
    """Re-encode an upload as JPEG with orientation applied and no EXIF (privacy, docs/16)."""
    rgb = decode_image(data, max_side=4096)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _order_quad(pts: F64) -> F64:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float64,
    )


def find_page(gray: U8) -> F64 | None:
    """Largest convex 4-point contour covering >= 25% of the frame, ordered TL,TR,BR,BL."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: F64 | None = None
    best_area = 0.25 * h * w
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        area = cv2.contourArea(approx)
        # reject the frame border itself
        if area > best_area and area < 0.98 * h * w:
            best_area = area
            best = _order_quad(approx.reshape(4, 2).astype(np.float64))
    return best


def warp_page(rgb: U8, quad: F64) -> tuple[U8, F64]:
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float64)
    hmat = cv2.getPerspectiveTransform(quad.astype(np.float32), dst.astype(np.float32))
    warped = cv2.warpPerspective(rgb, hmat, (width, height))
    return warped.astype(np.uint8), hmat.astype(np.float64)


def correct_illumination(gray: U8) -> U8:
    k = max(15, (min(gray.shape) // 20) | 1)
    background = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    norm = cv2.divide(gray, background, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm.astype(np.uint8)).astype(np.uint8)


def binarize(gray: U8, window: int | None = None, k: float | None = None) -> npt.NDArray[np.bool_]:
    q = thresholds()["quality"]
    win = window or int(q["sauvola_window"])
    win = win if win % 2 == 1 else win + 1
    kk = k if k is not None else float(q["sauvola_k"])
    thr = threshold_sauvola(gray, window_size=win, k=kk)  # type: ignore[no-untyped-call]
    ink: npt.NDArray[np.bool_] = gray < thr
    # drop speckle
    ink_u8 = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return ink_u8.astype(bool)


def quality_metrics(gray_raw: U8, ink: npt.NDArray[np.bool_], page_found: bool) -> dict[str, Any]:
    return {
        "blur": float(cv2.Laplacian(gray_raw, cv2.CV_64F).var()),
        "brightness": float(gray_raw.mean()),
        "ink_ratio": float(ink.mean()),
        "page_found": page_found,
    }


def quality_verdict(quality: dict[str, Any]) -> tuple[bool, str | None]:
    """(ok, retake tip). Page-not-found is not fatal (docs/05 §1.2)."""
    q = thresholds()["quality"]
    if quality["brightness"] < q["brightness_min"]:
        return False, "The photo is too dark. Try more light, and avoid shadows."
    if quality["brightness"] > q["brightness_max"]:
        return False, "The photo is washed out. Avoid glare and direct flash."
    if quality["blur"] < q["blur_min_laplacian_var"]:
        return False, "The photo is blurry. Hold the phone steady and move a bit closer."
    if quality["ink_ratio"] < q["ink_ratio_min"]:
        return False, "I can't see a drawing. Move closer so the circuit fills the frame."
    if quality["ink_ratio"] > q["ink_ratio_max"]:
        return False, "The page looks very busy. Photograph only the circuit on plain paper."
    return True, None


def preprocess(data: bytes) -> Preprocessed:
    rgb = decode_image(data)
    gray0 = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
    quad = find_page(gray0)
    if quad is not None:
        rgb, hmat = warp_page(rgb, quad)
        page_found = True
    else:
        hmat = np.eye(3, dtype=np.float64)
        page_found = False
    gray_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.uint8)
    gray = correct_illumination(gray_raw)
    ink = binarize(gray)
    return Preprocessed(rgb, gray, ink, hmat, quality_metrics(gray_raw, ink, page_found))
