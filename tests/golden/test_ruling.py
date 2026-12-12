"""B7 step 2: printed ruling is erased before wire tracing; wires survive."""

from __future__ import annotations

import cv2
import numpy as np
from app.config import thresholds
from app.perception.ruling import remove_dashes, remove_ruling

H, W = 600, 1200
BOX = (400.0, 200.0, 800.0, 400.0)  # the whole drawing region (components)


def cfg() -> dict:
    return thresholds()["wires"]["ruling"]


def test_long_line_leaving_the_drawing_is_erased_but_a_crossing_wire_stays() -> None:
    ink = np.zeros((H, W), np.uint8)
    cv2.line(ink, (0, 300), (W, 300), 1, 2)  # printed ruling, runs edge to edge
    cv2.line(ink, (600, 220), (600, 380), 1, 5)  # a pen wire crossing it
    out, n = remove_ruling(ink.astype(bool), [BOX], cfg())
    assert n >= 1
    assert not out[300, 100] and not out[300, 1100]  # ruling gone far from the wire
    assert out[300, 600] and out[250, 600] and out[350, 600]  # wire intact through the crossing


def test_pen_stroke_laid_along_the_ruling_is_kept() -> None:
    ink = np.zeros((H, W), np.uint8)
    cv2.line(ink, (0, 300), (W, 300), 1, 2)
    cv2.line(ink, (450, 300), (750, 300), 1, 7)  # a wire drawn right on the line, much thicker
    out, _ = remove_ruling(ink.astype(bool), [BOX], cfg())
    assert out[300, 600]
    assert not out[300, 100]


def test_wire_inside_the_drawing_region_is_not_ruling() -> None:
    ink = np.zeros((H, W), np.uint8)
    cv2.line(ink, (420, 300), (780, 300), 1, 3)  # long wire, but it stays among the components
    out, n = remove_ruling(ink.astype(bool), [BOX], cfg())
    assert n == 0 and out[300, 600]


def test_long_wire_that_stops_inside_the_photo_is_not_ruling() -> None:
    ink = np.zeros((H, W), np.uint8)
    cv2.line(ink, (150, 500), (1050, 500), 1, 3)  # bottom edge of a wire loop, far below the parts
    out, n = remove_ruling(ink.astype(bool), [BOX], cfg())
    assert n == 0 and out[500, 600]


def test_grid_dashes_are_dropped_and_a_thin_stretch_of_a_pen_stroke_survives() -> None:
    ink = np.zeros((H, W), np.uint8)
    for y in range(20, H - 20, 20):  # printed grid seen as hundreds of 1 px dashes
        for x in range(10, W - 20, 30):
            cv2.line(ink, (x, y), (x + 8, y), 1, 1)
    cv2.line(ink, (100, 310), (500, 310), 1, 7)  # pen wire...
    cv2.line(ink, (500, 310), (700, 310), 1, 1)  # ...with a faint thin stretch, same stroke
    out, n = remove_dashes(ink.astype(bool), thresholds()["wires"]["dashes"])
    assert n >= 800
    assert not out[20, 14]
    assert out[310, 200] and out[310, 650]


def test_a_page_with_few_thin_pieces_is_left_alone() -> None:
    ink = np.zeros((H, W), np.uint8)
    cv2.line(ink, (100, 100), (140, 100), 1, 1)
    out, n = remove_dashes(ink.astype(bool), thresholds()["wires"]["dashes"])
    assert n == 0 and out[100, 120]
