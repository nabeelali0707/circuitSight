"""Scorer unit tests on synthetic outputs (docs/11 §6 step 3)."""

from __future__ import annotations

import pytest

from eval.score import (
    ItemResult,
    any_hallucination_rate,
    coverage,
    error_type,
    hallucination_rate,
    holm,
    mcnemar_one_sided,
    micro_f1,
    paired_bootstrap,
    per_type_recall,
    risk_coverage,
    selective_micro_f1,
    summarize,
    type_f1,
    verdict_accuracy,
)


def it(sid, gold, pred, risk=0.0):
    return ItemResult(sid, set(gold), None if pred is None else set(pred), risk=risk)


ITEMS = [
    it("s1", [("C04", "D1")], [("C04", "D1")]),
    it("s2", [("C05", "D1")], [("C05", "D2"), ("C06", "V1")]),  # wrong component + extra
    it("s3", [], []),  # correct circuit, nothing reported
    it("s4", [("C03", "V1")], None, risk=3.0),  # abstained
]


def test_error_type() -> None:
    assert error_type("C04_LED_REVERSED") == "C04" and error_type("K01_CLAIM_VOLTAGE") == "K01"


def test_micro_and_type_f1() -> None:
    # tp=1 (s1); fp=2 (s2's two reports); fn=2 (s2's gold, abstained s4) -> p=r=f=1/3
    assert micro_f1(ITEMS) == pytest.approx(1 / 3)
    # types: s1 C04 tp; s2 C05 tp, C06 fp; s4 C03 fn -> p=2/3 r=2/3
    assert type_f1(ITEMS) == pytest.approx(2 / 3)


def test_hallucination_and_verdict() -> None:
    assert hallucination_rate(ITEMS) == pytest.approx(2 / 3)
    assert any_hallucination_rate(ITEMS) == pytest.approx(1 / 3)
    assert verdict_accuracy(ITEMS) == 1.0
    assert per_type_recall(ITEMS) == {"C03": 0.0, "C04": 1.0, "C05": 0.0}


def test_selective_and_risk_coverage() -> None:
    assert coverage(ITEMS) == 0.75
    assert selective_micro_f1(ITEMS) == pytest.approx(micro_f1(ITEMS[:3]))
    curve = risk_coverage(ITEMS, [0.0])
    assert curve == [
        {"threshold": 0.0, "coverage": 0.75, "selective_micro_f1": selective_micro_f1(ITEMS)}
    ]
    assert summarize(ITEMS)["n"] == 4


def test_perfect_and_empty_edge_cases() -> None:
    perfect = [it("a", [("C04", "D1")], [("C04", "D1")]), it("b", [], [])]
    assert micro_f1(perfect) == 1.0 and hallucination_rate(perfect) == 0.0
    assert micro_f1([it("c", [], [])]) == 1.0  # nothing to find, nothing reported


def test_paired_bootstrap_detects_a_clear_win() -> None:
    a = [it(f"s{i}", [("C04", "D1")], [("C04", "D1")]) for i in range(30)]
    b = [it(f"s{i}", [("C04", "D1")], [] if i % 2 else [("C04", "D1")]) for i in range(30)]
    res = paired_bootstrap(a, b, micro_f1, n=500, seed=1)
    assert res["diff"] > 0.2 and res["ci_low"] > 0


def test_mcnemar_and_holm() -> None:
    a = [it(f"s{i}", [("C04", "D1")], [("C04", "D1")]) for i in range(10)]
    b = [it(f"s{i}", [("C04", "D1")], []) for i in range(10)]
    r = mcnemar_one_sided(a, b, "C04")
    assert r["only_a"] == 10 and r["only_b"] == 0 and r["p_one_sided"] == pytest.approx(2**-10)
    assert holm({"H1": 0.01, "H2": 0.04, "H3": 0.03}) == {"H1": True, "H3": False, "H2": False}
    assert holm({"H1": 0.01, "H2": 0.02, "H3": 0.03}) == {"H1": True, "H2": True, "H3": True}
