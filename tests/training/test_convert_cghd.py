"""CGHD (Pascal VOC) -> YOLO conversion on a tiny synthetic sample."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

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


def plain_map(tmp_path) -> Path:
    """The shipped class map minus the explicit drafter split and oversampling (ADR-0014)."""
    data = yaml.safe_load(cc.CLASS_MAP.read_text(encoding="utf-8"))
    data.pop("split_drafters", None)
    data.pop("oversample", None)
    out = tmp_path / "plain_class_map.yaml"
    out.write_text(yaml.safe_dump(data), encoding="utf-8")
    return out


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
    m = cc.convert(src, out, seed=1234, class_map=plain_map(tmp_path), local_yaml=local_yaml)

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


def _write_voc(base: Path, fn: str, xml_size: tuple[int, int], objs: str) -> None:
    (base / "annotations" / f"{Path(fn).stem}.xml").write_text(
        VOC.format(fn=fn, objects=objs).replace(
            "<width>200</width><height>100</height>",
            f"<width>{xml_size[0]}</width><height>{xml_size[1]}</height>",
        )
    )


def test_placeholder_xml_size_uses_real_image_size(tmp_path) -> None:
    """CGHD drafters -1/29/30 write <size> 1000x1000; boxes are pixels of the real photo."""
    base = tmp_path / "drafter_1"
    (base / "images").mkdir(parents=True)
    (base / "annotations").mkdir(parents=True)
    cv2.imwrite(str(base / "images" / "a.jpg"), np.full((200, 400, 3), 255, np.uint8))
    _write_voc(base, "a.jpg", (1000, 1000), OBJ.format(n="resistor", a=100, b=50, c=300, d=150))
    item = cc.parse_voc(base / "annotations" / "a.xml", cc._index_images(tmp_path))
    assert item is not None
    assert (item.width, item.height) == (400, 200) and item.size_corrected
    lines, bad = cc.yolo_lines(item, ["resistor", "other"], {"resistor": "resistor"})
    assert bad == 0 and lines == ["0 0.500000 0.500000 0.500000 0.500000"]


def test_xml_size_kept_when_it_matches_the_image(tmp_path) -> None:
    base = tmp_path / "drafter_1"
    (base / "images").mkdir(parents=True)
    (base / "annotations").mkdir(parents=True)
    cv2.imwrite(str(base / "images" / "a.jpg"), np.full((100, 200, 3), 255, np.uint8))
    _write_voc(base, "a.jpg", (200, 100), OBJ.format(n="resistor", a=10, b=10, c=50, d=30))
    item = cc.parse_voc(base / "annotations" / "a.xml", cc._index_images(tmp_path))
    assert item is not None and (item.width, item.height) == (200, 100)
    assert not item.size_corrected


def test_placeholder_size_follows_exif_rotation(tmp_path) -> None:
    """Ultralytics reads photos upright (EXIF applied), so the real size is the rotated one."""
    from PIL import Image

    base = tmp_path / "drafter_1"
    (base / "images").mkdir(parents=True)
    (base / "annotations").mkdir(parents=True)
    exif = Image.Exif()
    exif[274] = 6  # rotate 90°: stored 200 wide x 400 high, shown 400 x 200
    Image.new("RGB", (200, 400), "white").save(base / "images" / "a.jpg", exif=exif)
    _write_voc(base, "a.jpg", (1000, 1000), OBJ.format(n="resistor", a=100, b=50, c=300, d=150))
    item = cc.parse_voc(base / "annotations" / "a.xml", cc._index_images(tmp_path))
    assert item is not None and (item.width, item.height) == (400, 200)


def test_manifest_counts_corrected_sizes(tmp_path) -> None:
    src = tmp_path / "cghd"
    make_cghd(src, drafters=3, per=1)
    xml = next((src / "drafter_1" / "annotations").glob("*.xml"))
    xml.write_text(
        xml.read_text().replace(
            "<width>200</width><height>100</height>", "<width>1000</width><height>1000</height>"
        )
    )
    cmap = plain_map(tmp_path)
    m = cc.convert(
        src, tmp_path / "out" / "y", seed=1, class_map=cmap, local_yaml=None, make_zip=False
    )
    assert m["xml_size_corrected"] == 1


# ------------------------------------------------------------------ ADR-0011


def test_class_map_remaps_optocoupler_leds() -> None:
    rules = cc.load_contained_remaps()
    assert [(r.name, r.to) for r in rules] == [("diode.light_emitting", "other")]
    assert set(rules[0].inside) == {"optocoupler", "integrated_circuit"}


def test_led_inside_optocoupler_becomes_other_but_nearby_led_stays() -> None:
    rule = cc.ContainedRemap("diode.light_emitting", ("optocoupler",), 0.8, "other")
    item = cc.Item(
        Path("x.xml"),
        Path("x.jpg"),
        400,
        100,
        None,
        [
            cc.Box("optocoupler", 10, 10, 110, 90),
            cc.Box("diode.light_emitting", 20, 30, 50, 60),  # fully inside
            cc.Box("diode.light_emitting", 100, 30, 130, 60),  # a third inside
            cc.Box("diode.light_emitting", 200, 30, 230, 60),  # outside, nearby
            cc.Box("diode", 30, 30, 60, 60),  # other names are untouched
        ],
    )
    assert cc.contained_overrides(item, [rule]) == {1: "other"}
    classes = ["led", "diode", "other"]
    cmap = {"diode.light_emitting": "led", "diode": "diode"}
    lines, _ = cc.yolo_lines(item, classes, cmap, cc.contained_overrides(item, [rule]))
    assert [ln.split()[0] for ln in lines] == ["2", "2", "0", "0", "1"]


def test_manifest_counts_contained_remaps(tmp_path) -> None:
    base = tmp_path / "cghd" / "drafter_1"
    (base / "images").mkdir(parents=True)
    (base / "annotations").mkdir(parents=True)
    cv2.imwrite(str(base / "images" / "C1_D1_P1.jpg"), np.full((100, 200, 3), 255, np.uint8))
    objs = OBJ.format(n="optocoupler", a=10, b=10, c=110, d=90) + OBJ.format(
        n="diode.light_emitting", a=20, b=30, c=50, d=60
    )
    (base / "annotations" / "C1_D1_P1.xml").write_text(VOC.format(fn="C1_D1_P1.jpg", objects=objs))
    cmap = plain_map(tmp_path)
    m = cc.convert(
        tmp_path / "cghd", tmp_path / "out", 1, class_map=cmap, local_yaml=None, make_zip=False
    )
    remapped = {k: v for s in m["contained_remapped"].values() for k, v in s.items()}
    assert remapped == {"diode.light_emitting->other": 1}
    assert sum(c.get("led", 0) for c in m["boxes_per_class"].values()) == 0


def test_bad_contained_remap_is_rejected(tmp_path) -> None:
    data = yaml.safe_load(cc.CLASS_MAP.read_text(encoding="utf-8"))
    data["contained_remap"][0]["to"] = "transistor"
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        cc.load_contained_remaps(bad)
    data["contained_remap"][0].update(to="other", min_inside=0)
    bad.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        cc.load_contained_remaps(bad)


# ---- ADR-0014: explicit drafter split and LED oversampling


def test_shipped_map_has_explicit_split_and_oversampling() -> None:
    split = cc.load_split_drafters(cc.CLASS_MAP)
    assert split is not None
    assert not set(split["val"]) & set(split["test"])
    assert {"9", "24"} <= set(split["val"])  # LED-rich drafters moved to val
    assert split["test"] == ["3", "11", "13", "15", "20"]  # the test drafters did not change
    from training.oversample import load_oversample

    rule = load_oversample(cc.CLASS_MAP)
    assert rule is not None and rule.classes == ("led",) and rule.extra_copies == 1


def test_explicit_split_names_drafters_and_rejects_unknown(tmp_path) -> None:
    src = tmp_path / "cghd"
    make_cghd(src, drafters=6, per=2)
    items, _ = cc.collect(src)
    ds = sorted({it.drafter for it in items if it.drafter})
    got, how = cc.assign_splits(items, 1, explicit={"val": [ds[0]], "test": [ds[1]]})
    assert how == "drafter"
    for it in items:
        assert got[it.key] == {ds[0]: "val", ds[1]: "test"}.get(it.drafter, "train")
    with pytest.raises(ValueError, match="not in the data"):
        cc.assign_splits(items, 1, explicit={"val": ["999"], "test": []})
    with pytest.raises(ValueError, match="both val and test"):
        bad = tmp_path / "bad.yaml"
        data = yaml.safe_load(cc.CLASS_MAP.read_text(encoding="utf-8"))
        data["split_drafters"] = {"val": ["1"], "test": ["1"]}
        bad.write_text(yaml.safe_dump(data), encoding="utf-8")
        cc.load_split_drafters(bad)


def test_oversample_copies_only_train_images_with_the_class(tmp_path) -> None:
    from training.oversample import Oversample, add_oversampled_copies

    classes = ["resistor", "led", "diode"]
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        two_boxes = "1 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n"
        rows = (("a", two_boxes), ("b", "2 0.5 0.5 0.1 0.1\n"))
        for stem, label in rows:
            Image.new("RGB", (20, 20), "white").save(tmp_path / "images" / split / f"{stem}.png")
            (tmp_path / "labels" / split / f"{stem}.txt").write_text(label)
    res = add_oversampled_copies(tmp_path, classes, Oversample(("led",), 2))
    assert res["images"] == 2 and res["boxes_extra"] == {"led": 2, "resistor": 2}
    assert sorted(p.name for p in (tmp_path / "labels" / "train").iterdir()) == [
        "a.txt",
        "a_dup1.txt",
        "a_dup2.txt",
        "b.txt",
    ]
    assert len(list((tmp_path / "labels" / "val").iterdir())) == 2  # val untouched
    assert (tmp_path / "labels" / "train" / "a_dup1.txt").read_text() == (
        tmp_path / "labels" / "train" / "a.txt"
    ).read_text()
    # a second run copies the originals again but never the copies themselves
    assert add_oversampled_copies(tmp_path, classes, Oversample(("led",), 1))["images"] == 1
