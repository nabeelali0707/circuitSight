"""CGHD (Pascal VOC) -> YOLO conversion on a tiny synthetic sample."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from training import convert_cghd as cc

VOC = """<annotation>
  <folder>images</folder><filename>{fn}</filename>
  <size><width>200</width><height>100</height><depth>3</depth></size>
  {objects}
</annotation>"""
OBJ = (
    "<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin>"
    "<xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
)


def make_cghd(root: Path, drafters: int = 4, per: int = 3, with_drafter: bool = True) -> None:
    for d in range(1, drafters + 1):
        base = root / (f"drafter_{d}" if with_drafter else f"set{d}")
        (base / "images").mkdir(parents=True)
        (base / "annotations").mkdir(parents=True)
        for i in range(per):
            fn = f"C{d}_D{i}_P1.jpg"
            cv2.imwrite(str(base / "images" / fn), np.full((100, 200, 3), 255, np.uint8))
            objs = [
                OBJ.format(n="resistor", a=10, b=10, c=50, d=30),
                OBJ.format(n="diode.light_emitting", a=60, b=20, c=90, d=60),
                OBJ.format(n="mystery.part", a=100, b=10, c=150, d=40),
                OBJ.format(n="resistor", a=5, b=5, c=5.5, d=50),  # degenerate
                OBJ.format(n="text", a=150, b=60, c=260, d=90),  # clipped to the image
            ]
            (base / "annotations" / f"C{d}_D{i}_P1.xml").write_text(
                VOC.format(fn=fn, objects="".join(objs))
            )


def test_class_map_and_seed_load() -> None:
    classes, cmap = cc.load_class_map()
    assert classes[-1] == "other" and cmap["diode.light_emitting"] == "led"
    assert isinstance(cc.global_seed(), int)


def test_yolo_lines_normalize_clip_and_map() -> None:
    classes = ["resistor", "led", "text", "other"]
    cmap = {"resistor": "resistor", "diode.light_emitting": "led", "text": "text"}
    item = cc.Item(
        Path("x.xml"),
        Path("x.jpg"),
        200,
        100,
        None,
        [
            cc.Box("resistor", 10, 10, 50, 30),
            cc.Box("mystery.part", 100, 10, 150, 40),
            cc.Box("text", 150, 60, 260, 90),
            cc.Box("resistor", 5, 5, 5.5, 50),
        ],
    )
    lines, bad = cc.yolo_lines(item, classes, cmap)
    assert bad == 1
    assert lines[0] == "0 0.150000 0.200000 0.200000 0.200000"
    assert lines[1].startswith("3 ")  # unmapped -> other
    assert lines[2] == "2 0.875000 0.750000 0.250000 0.300000"  # x2 clipped to 200


def test_convert_by_drafter_end_to_end(tmp_path) -> None:
    src = tmp_path / "cghd"
    make_cghd(src, drafters=6, per=2)
    out = tmp_path / "out" / "cghd_yolo"
    local_yaml = tmp_path / "data.yaml"
    m = cc.convert(src, out, seed=1234, local_yaml=local_yaml)

    assert m["split_by"] == "drafter"
    assert sum(m["images_per_split"].values()) == 12
    assert m["unmapped_cghd_classes"] == {"mystery.part": 12}
    assert m["degenerate_boxes_dropped"] == 12
    # no drafter in two splits
    seen: dict[str, set[str]] = {}
    for s in ("train", "val", "test"):
        for p in (out / "images" / s).iterdir():
            seen.setdefault(p.name.split("_")[0], set()).add(s)
    assert all(len(v) == 1 for v in seen.values())

    labels = list((out / "labels" / "train").glob("*.txt"))
    assert labels and all(len(p.read_text().splitlines()) == 4 for p in labels)
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["path"] == "." and data["names"][0] == "resistor"
    assert yaml.safe_load(local_yaml.read_text())["path"] == out.resolve().as_posix()
    assert json.loads((out / "manifest.json").read_text())["seed"] == 1234
    assert (out / "unmapped_classes.txt").read_text() == "mystery.part\t12\n"

    with zipfile.ZipFile(m["zip"]) as z:
        names = z.namelist()
    assert "cghd_yolo/data.yaml" in names and any(n.startswith("cghd_yolo/images/") for n in names)
    assert len(m["zip_sha256"]) == 64


def test_split_falls_back_to_images_and_is_seeded(tmp_path) -> None:
    src = tmp_path / "cghd"
    make_cghd(src, drafters=2, per=10, with_drafter=False)
    items, problems = cc.collect(src)
    assert len(items) == 20 and problems == {}
    a, how = cc.assign_splits(items, seed=7)
    b, _ = cc.assign_splits(items, seed=7)
    assert how == "image" and a == b
    counts = {s: list(a.values()).count(s) for s in ("train", "val", "test")}
    assert counts["train"] >= 12 and counts["val"] >= 2 and counts["test"] >= 2


def test_missing_images_are_reported_not_fatal(tmp_path) -> None:
    src = tmp_path / "cghd"
    make_cghd(src, drafters=1, per=2)
    next((src / "drafter_1" / "images").iterdir()).unlink()
    items, problems = cc.collect(src)
    assert len(items) == 1 and problems == {"no_image_or_not_voc": 1}


def test_bad_class_map_is_rejected(tmp_path) -> None:
    bad = tmp_path / "map.yaml"
    bad.write_text("v1_classes: [resistor]\ncghd_map: {resistor: [resistor]}\n")
    with pytest.raises(ValueError, match="other"):
        cc.load_class_map(bad)
    bad.write_text("v1_classes: [resistor, other]\ncghd_map: {led: [x]}\n")
    with pytest.raises(ValueError, match="not in v1_classes"):
        cc.load_class_map(bad)


def test_drafter_from_cghd_folders() -> None:
    from pathlib import Path

    from training.convert_cghd import _drafter

    assert _drafter(Path("cghd/drafter_12/annotations/C1_D10_P1.xml")) == "12"
    assert _drafter(Path("cghd/drafter_-1/annotations/C-10_D1_P1.xml")) == "-1"
    assert (
        _drafter(Path("cghd/other/C1_D10_P1.xml")) is None
    )  # the D in file names is not the drafter
