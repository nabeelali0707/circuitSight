"""B5 dev-set tools: annotation validation, pair labels, id matching (eval/datasets/devset.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.datasets import devset


def write(tmp_path: Path, **over) -> Path:
    d = {
        "photo": "x",
        "components": {"V1": {"kind": "battery", "box": 0}, "R1": {"kind": "resistor", "box": 1}},
        "nets": [["V1.pos", "R1.a"], ["R1.b", "V1.neg"]],
        "open": [],
    }
    d.update(over)
    p = tmp_path / "x.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def test_valid_annotation_has_no_problems(tmp_path: Path) -> None:
    assert devset.validate(write(tmp_path)) == []


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"nets": [["V1.pos", "R1.a"], ["R1.b", "V1.nope"]]}, "unknown terminal"),
        ({"nets": [["V1.pos", "R1.a"], ["R1.a", "R1.b", "V1.neg"]]}, "appears in 2 nets"),
        ({"nets": [["V1.pos", "R1.a"]]}, "neither in a net nor open"),
        ({"nets": [["V1.pos"], ["R1.a", "R1.b", "V1.neg"]]}, "fewer than 2"),
        ({"nets": [["V1.pos", "R1.a"], ["R1.b", "V1.neg"]], "open": ["R1.b"]}, "both open"),
    ],
)
def test_validation_catches_mistakes(tmp_path: Path, over: dict, needle: str) -> None:
    assert any(needle in e for e in devset.validate(write(tmp_path, **over)))


def test_open_terminals_are_allowed(tmp_path: Path) -> None:
    p = write(tmp_path, nets=[["V1.pos", "R1.a"]], open=["R1.b", "V1.neg"])
    assert devset.validate(p) == []


def test_pairs_are_every_two_terminals_on_a_net(tmp_path: Path) -> None:
    p = write(tmp_path, nets=[["V1.pos", "R1.a", "R1.b"], ["V1.neg", "V1.neg2"]])
    assert len(devset.pairs(p)) == 3 + 1
    assert frozenset({"V1.pos", "R1.b"}) in devset.pairs(p)


def box(x: float, y: float, w: float = 20) -> tuple[float, float, float, float]:
    return (x - w / 2, y - w / 2, x + w / 2, y + w / 2)


def comp(cid: str, kind: str, x: float, y: float) -> dict:
    return {"id": cid, "kind": kind, "bbox": box(x, y), "box": 0}


def test_id_match_follows_position_not_order() -> None:
    ref = [
        comp("R1", "resistor", 100, 50),
        comp("R2", "resistor", 100, 250),
        comp("V1", "battery", 0, 150),
    ]
    # a rescaled, slightly shifted photo where the list order is different
    other = [
        comp("V1", "battery", 10, 160),
        comp("R1", "resistor", 110, 260),
        comp("R2", "resistor", 110, 60),
    ]
    got = devset.match_ids(ref, other)
    assert got is not None and got[0] == {"R1": "R2", "R2": "R1", "V1": "V1"}


def test_id_match_refuses_when_kinds_differ_or_it_is_ambiguous() -> None:
    ref = [comp("R1", "resistor", 100, 50), comp("V1", "battery", 0, 150)]
    assert (
        devset.match_ids(ref, [comp("R1", "resistor", 100, 50), comp("D1", "diode", 0, 150)])
        is None
    )
    # two resistors almost on top of each other: the pairing is a coin flip, so refuse
    twin = [
        comp("R1", "resistor", 100, 50),
        comp("R2", "resistor", 101, 51),
        comp("V1", "battery", 0, 150),
    ]
    assert devset.match_ids(twin, twin) is None


def test_shipped_annotations_are_valid_and_never_use_test_drafters() -> None:
    files = sorted(devset.DEV_DIR.glob("*.json"))
    assert files, "no annotation files; run: python -m eval.datasets.devset build"
    test_drafters = {"3", "11", "13", "15", "20"}
    for f in files:
        assert devset.validate(f) == [], f.name
        d = json.loads(f.read_text(encoding="utf-8"))
        assert d["drafter"] not in test_drafters, f.name
        assert d["status"] in {"draft", "reviewed"}
