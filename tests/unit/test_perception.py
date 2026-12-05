import io

import cv2
import numpy as np
import pytest
from app.perception.netlist import PerceptionError, UnionFind, build_netlist
from app.perception.preprocess import (
    decode_image,
    preprocess,
    quality_verdict,
    strip_exif_jpeg,
)
from app.perception.scoring import exact_match, net_f1
from app.schemas import Terminal, make_two_terminal
from app.sim.builder import build
from PIL import Image


# ------------------------------------------------------------------ union-find / netlist
def test_union_find() -> None:
    uf = UnionFind(["a", "b", "c", "d"])
    uf.union("a", "b")
    uf.union("c", "b")
    assert uf.find("c") == uf.find("a") == "a"
    assert len(uf.groups()) == 2


def _comp(cid: str, kind: str, xy: list[tuple[float, float]]):
    c = make_two_terminal(cid, kind)  # type: ignore[arg-type]
    for t, p in zip(c.terminals, xy, strict=True):
        t.xy = p
    return c


def test_build_netlist_names_and_ground() -> None:
    v1 = _comp("V1", "battery", [(10, 50), (10, 150)])
    r1 = _comp("R1", "resistor", [(50, 10), (150, 10)])
    d1 = _comp("D1", "led", [(200, 50), (200, 150)])
    gnd = make_two_terminal("G1", "ground")
    gnd.terminals[0].xy = (100, 200)
    groups = [{"V1.pos", "R1.a"}, {"R1.b", "D1.anode"}, {"D1.cathode", "V1.neg", "G1.gnd"}]
    rep = build_netlist([v1, r1, d1, gnd], groups)
    nl = rep.netlist
    assert rep.ground_from_symbol and not rep.unattached
    assert nl.net_of(v1, "neg") == "N0"
    assert nl.net_of(v1, "pos") == "N1"  # leftmost first terminal
    assert nl.net_of(r1, "b") == "N2"
    assert nl.nets[0].is_ground


def test_build_netlist_without_ground_symbol_uses_source_neg() -> None:
    v1 = _comp("V1", "battery", [(0, 0), (0, 10)])
    r1 = _comp("R1", "resistor", [(5, 0), (5, 10)])
    rep = build_netlist([v1, r1], [{"V1.pos", "R1.a"}, {"V1.neg", "R1.b"}])
    assert rep.netlist.net_of(v1, "neg") == "N0"
    assert not rep.netlist.nets[0].is_ground


def test_build_netlist_reports_unattached_and_unknown() -> None:
    v1 = _comp("V1", "battery", [(0, 0), (0, 10)])
    r1 = _comp("R1", "resistor", [(5, 0), (5, 10)])
    rep = build_netlist([v1, r1], [{"V1.pos", "R1.a", "X9.a"}])
    assert rep.unattached == ["R1.b", "V1.neg"]
    assert any("unknown" in i for i in rep.issues)


def test_duplicate_terminal_ids_rejected() -> None:
    a = _comp("R1", "resistor", [(0, 0), (1, 1)])
    b = _comp("R1", "resistor", [(0, 0), (1, 1)])
    with pytest.raises(PerceptionError):
        build_netlist([a, b], [])


def test_terminal_model_roles() -> None:
    assert Terminal(id="X.a", role="a").xy == (0.0, 0.0)


# ------------------------------------------------------------------ scoring
def _led(rev: bool):
    return build(
        [
            ("V1", "battery", 9, "N1", "N0"),
            ("R1", "resistor", 470, "N1", "N2"),
            ("D1", "led", None, *(("N0", "N2") if rev else ("N2", "N0"))),
        ]
    )


def test_exact_match_is_polarity_aware() -> None:
    assert exact_match(_led(False), _led(False))
    assert not exact_match(_led(False), _led(True))


def test_exact_match_ignores_net_names() -> None:
    a = build([("V1", "battery", 9, "N1", "N0"), ("R1", "resistor", 1, "N1", "N0")])
    b = build([("V1", "battery", 9, "N7", "N3"), ("R1", "resistor", 1, "N7", "N3")])
    assert exact_match(a, b)
    assert net_f1(a, a) == 1.0


def test_net_f1_partial() -> None:
    gold = _led(False)
    pred = build(
        [
            ("V1", "battery", 9, "N1", "N0"),
            ("R1", "resistor", 470, "N1", "N2"),
            ("D1", "led", None, "N3", "N0"),  # R1.b not joined to D1.anode
        ]
    )
    assert 0 < net_f1(pred, gold) < 1


# ------------------------------------------------------------------ preprocess
def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _synthetic_photo(blur: bool = False, dark: bool = False) -> bytes:
    img = np.full((900, 1200, 3), 60, np.uint8)  # dark desk
    page = np.array([[150, 80], [1050, 120], [1020, 840], [170, 800]], np.int32)
    cv2.fillPoly(img, [page], (235, 235, 230))
    # a hand-drawn-ish loop with a resistor zigzag
    cv2.rectangle(img, (350, 300), (850, 600), (30, 30, 30), 4)
    pts = np.array([[500, 300], [520, 270], [550, 330], [580, 270], [610, 330], [630, 300]])
    cv2.polylines(img, [pts.astype(np.int32)], False, (30, 30, 30), 4)
    if blur:
        img = cv2.GaussianBlur(img, (51, 51), 20)
    if dark:
        img = (img * 0.12).astype(np.uint8)
    return _png(img)


def test_preprocess_finds_page_and_ink() -> None:
    pp = preprocess(_synthetic_photo())
    assert pp.quality["page_found"]
    assert 0.002 < pp.quality["ink_ratio"] < 0.2
    assert pp.ink.shape == pp.gray.shape
    ok, tip = quality_verdict(pp.quality)
    assert ok and tip is None


def test_quality_gate_blur_and_dark() -> None:
    ok, tip = quality_verdict(preprocess(_synthetic_photo(blur=True)).quality)
    assert not ok and tip is not None
    ok, tip = quality_verdict(preprocess(_synthetic_photo(dark=True)).quality)
    assert not ok and "dark" in tip


def test_decode_resizes_and_rejects_garbage() -> None:
    big = np.zeros((4000, 3000, 3), np.uint8)
    assert max(decode_image(_png(big)).shape[:2]) == 1600
    with pytest.raises(PerceptionError):
        decode_image(b"not an image")


def test_strip_exif_removes_metadata() -> None:
    img = Image.fromarray(np.full((40, 60, 3), 200, np.uint8))
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90
    exif[0x010F] = "SecretPhoneMaker"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    out = strip_exif_jpeg(buf.getvalue())
    reopened = Image.open(io.BytesIO(out))
    assert b"SecretPhoneMaker" not in out
    assert not reopened.getexif()
    assert reopened.size == (40, 60)  # orientation applied before stripping
