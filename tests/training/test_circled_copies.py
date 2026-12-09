"""Synthetic circled LED/diode copies (ADR-0012): train only, seeded, boxes grow to the circle."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from training import circled_copies as cc
from training.convert_cghd import CLASS_MAP, load_class_map

CLASSES = ["resistor", "led", "diode", "other"]
RULE = cc.CircledCopies("led", "diode", 1, ("led", "diode"), 0.5)


def _symbol_image(path: Path) -> None:
    img = Image.new("RGB", (200, 100), "white")
    d = ImageDraw.Draw(img)
    d.polygon([(60, 30), (60, 70), (90, 50)], outline=(20, 30, 160), width=3)
    d.line([(90, 30), (90, 70)], fill=(20, 30, 160), width=3)
    img.save(path)


def _dataset(root: Path) -> None:
    for s in ("train", "val"):
        (root / "images" / s).mkdir(parents=True)
        (root / "labels" / s).mkdir(parents=True)
    rows = {
        "a_led": "1 0.375 0.5 0.2 0.5\n0 0.1 0.1 0.1 0.1\n",
        "b_diode": "2 0.375 0.5 0.2 0.5\n",
        "c_diode": "2 0.375 0.5 0.2 0.5\n",
        "d_res": "0 0.375 0.5 0.2 0.5\n",
    }
    for split in ("train", "val"):
        for stem, text in rows.items():
            _symbol_image(root / "images" / split / f"{stem}.png")
            (root / "labels" / split / f"{stem}.txt").write_text(text)


def test_circled_copies_off_in_shipped_map_and_loads_when_enabled(tmp_path: Path) -> None:
    assert cc.load_circled_copies(CLASS_MAP) is None  # ADR-0012: tried, not adopted
    classes, _ = load_class_map()
    on = tmp_path / "map.yaml"
    on.write_text(
        f"v1_classes: {classes}\n"
        "circled_copies: {every_image_with: led, plus_images_with: diode, plus_count: 5, "
        "circle_classes: [led, diode], p_circle: 0.5}\n"
    )
    rule = cc.load_circled_copies(on)
    assert rule is not None and rule.every_image_with == "led" and rule.plus_count == 5


def test_bad_rule_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "map.yaml"
    base = (
        "v1_classes: [led, diode, other]\n"
        "circled_copies: {every_image_with: led, plus_images_with: diode, "
    )
    p.write_text(base + "plus_count: 1, circle_classes: [lamp], p_circle: 0.5}\n")
    with pytest.raises(ValueError, match="not in v1_classes"):
        cc.load_circled_copies(p)
    p.write_text(base + "plus_count: 1, circle_classes: [led], p_circle: 0}\n")
    with pytest.raises(ValueError, match="p_circle"):
        cc.load_circled_copies(p)
    p.write_text("v1_classes: [led, other]\n")
    assert cc.load_circled_copies(p) is None


def test_ink_colour_and_stroke_width_follow_the_drawing() -> None:
    img = Image.new("RGB", (60, 60), "white")
    ImageDraw.Draw(img).line([(10, 30), (50, 30)], fill=(20, 30, 160), width=4)
    ImageDraw.Draw(img).line([(30, 10), (30, 50)], fill=(20, 30, 160), width=4)
    colour, width = cc._ink(np.asarray(img))
    assert colour == (20, 30, 160) and 3 <= width <= 5


def test_circle_is_drawn_around_the_box_and_box_grows() -> None:
    img = Image.new("RGB", (200, 100), "white")
    ImageDraw.Draw(img).line([(60, 50), (90, 50)], fill=(0, 0, 0), width=3)
    box = (55.0, 25.0, 95.0, 75.0)
    grown = cc.draw_circle(img, box, random.Random(1))
    assert grown[0] <= box[0] and grown[1] <= box[1] and grown[2] >= box[2] and grown[3] >= box[3]
    assert grown[0] >= 0 and grown[3] <= 100  # clipped to the image
    a = np.asarray(img).mean(axis=2)
    ring = a[int(grown[1]) : int(grown[3]), int(grown[0]) : int(grown[2])]
    assert (ring < 128).sum() > 100  # the circle is drawn
    assert (a[:, :40] > 250).all()  # nothing drawn far from the symbol


def test_copies_are_train_only_seeded_and_keep_other_boxes(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _dataset(root)
    m = cc.add_circled_copies(root, CLASSES, RULE, seed=3)
    copies = sorted(p.stem for p in (root / "labels" / "train").glob(f"*{cc.SUFFIX}.txt"))
    assert (
        m["images"] == 2 and len(copies) == 2 and "a_led_circ" in copies
    )  # every LED image + 1 diode image
    assert "d_res_circ" not in copies
    assert not list((root / "labels" / "val").glob(f"*{cc.SUFFIX}*"))  # val untouched
    assert sum(m["boxes_circled"].values()) >= 2
    a = (root / "labels" / "train" / "a_led_circ.txt").read_text().splitlines()
    assert len(a) == 2 and a[1].startswith("0 0.100000 0.100000")  # resistor box unchanged
    w = float(a[0].split()[3])
    assert a[0].startswith("1 ") and w > 0.2  # LED box grew to hold its circle
    assert Image.open(root / "images" / "train" / "a_led_circ.jpg").size == (200, 100)

    other = tmp_path / "ds2"
    _dataset(other)
    assert cc.add_circled_copies(other, CLASSES, RULE, seed=3) == m
    for stem in copies:
        assert (root / "labels" / "train" / f"{stem}.txt").read_text() == (
            other / "labels" / "train" / f"{stem}.txt"
        ).read_text()


def test_copy_follows_exif_rotation(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    _dataset(root)
    img = Image.open(root / "images" / "train" / "a_led.png").convert("RGB")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 on display
    (root / "images" / "train" / "a_led.png").unlink()
    img.save(root / "images" / "train" / "a_led.jpg", exif=exif)
    cc.add_circled_copies(root, CLASSES, RULE, seed=3)
    out = Image.open(root / "images" / "train" / "a_led_circ.jpg")
    assert out.size == (100, 200) and not out.getexif().get(0x0112)
