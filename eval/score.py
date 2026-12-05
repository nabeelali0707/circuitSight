"""Scoring for the D-CS benchmark (docs/11 §4). Pure functions, unit-tested on synthetic outputs.

Unit of analysis: the sketch. A system output is the set of (error_type, component) pairs it
reports, or None when it abstained. error_type is the 3-character check prefix ("C04", "K01").
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

Pair = tuple[str, str]  # (error_type, component)


def error_type(check_id: str) -> str:
    return check_id.split("_", 1)[0][:3]


@dataclass
class ItemResult:
    sketch_id: str
    gold: set[Pair]
    pred: set[Pair] | None  # None = abstained / needs_retake / no output
    risk: float = 0.0  # unresolved ambiguity mass, for risk-coverage curves
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    questions: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def answered(self) -> bool:
        return self.pred is not None


# ------------------------------------------------------------------ core metrics


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def micro_f1(items: Sequence[ItemResult], abstain_as_empty: bool = True) -> float:
    """Pair-level micro-F1. Abstentions count as "reported nothing" unless excluded upstream."""
    tp = fp = fn = 0
    for it in items:
        pred = it.pred if it.pred is not None else (set() if abstain_as_empty else None)
        if pred is None:
            continue
        tp += len(pred & it.gold)
        fp += len(pred - it.gold)
        fn += len(it.gold - pred)
    return _prf(tp, fp, fn)[2]


def type_f1(items: Sequence[ItemResult]) -> float:
    """Coarse sketch-level error-type F1 (component names ignored)."""
    tp = fp = fn = 0
    for it in items:
        pred = {e for e, _ in (it.pred or set())}
        gold = {e for e, _ in it.gold}
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    return _prf(tp, fp, fn)[2]


def hallucination_rate(items: Sequence[ItemResult]) -> float:
    """Reported pairs not in gold / all reported pairs (answered sketches only)."""
    reported = sum(len(it.pred) for it in items if it.pred is not None)
    wrong = sum(len(it.pred - it.gold) for it in items if it.pred is not None)
    return wrong / reported if reported else 0.0


def any_hallucination_rate(items: Sequence[ItemResult]) -> float:
    answered = [it for it in items if it.pred is not None]
    if not answered:
        return 0.0
    return sum(1 for it in answered if it.pred - it.gold) / len(answered)  # type: ignore[operator]


def per_type_recall(items: Sequence[ItemResult]) -> dict[str, float]:
    hits: dict[str, int] = {}
    total: dict[str, int] = {}
    for it in items:
        for pair in it.gold:
            total[pair[0]] = total.get(pair[0], 0) + 1
            if it.pred is not None and pair in it.pred:
                hits[pair[0]] = hits.get(pair[0], 0) + 1
    return {t: hits.get(t, 0) / n for t, n in sorted(total.items())}


def verdict_accuracy(items: Sequence[ItemResult]) -> float:
    """'Has an error' vs 'is correct', answered sketches only."""
    answered = [it for it in items if it.pred is not None]
    if not answered:
        return 0.0
    ok = sum(1 for it in answered if bool(it.pred) == bool(it.gold))
    return ok / len(answered)


def coverage(items: Sequence[ItemResult]) -> float:
    return sum(1 for it in items if it.answered) / len(items) if items else 0.0


def selective_micro_f1(items: Sequence[ItemResult]) -> float:
    return micro_f1([it for it in items if it.answered])


def risk_coverage(
    items: Sequence[ItemResult], thresholds: Iterable[float] | None = None
) -> list[dict[str, float]]:
    """Sweep an abstention threshold on `risk`: abstain when risk > t (on top of own abstains)."""
    ts = sorted(set(thresholds if thresholds is not None else [it.risk for it in items] + [0.0]))
    curve = []
    for t in ts:
        kept = [it for it in items if it.answered and it.risk <= t]
        curve.append(
            {
                "threshold": t,
                "coverage": len(kept) / len(items) if items else 0.0,
                "selective_micro_f1": micro_f1(kept) if kept else 0.0,
            }
        )
    return curve


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(items: Sequence[ItemResult]) -> dict[str, Any]:
    lat = [it.latency_ms for it in items]
    return {
        "n": len(items),
        "coverage": round(coverage(items), 4),
        "micro_f1": round(micro_f1(items), 4),
        "selective_micro_f1": round(selective_micro_f1(items), 4),
        "type_f1": round(type_f1(items), 4),
        "hallucination_rate": round(hallucination_rate(items), 4),
        "any_hallucination_rate": round(any_hallucination_rate(items), 4),
        "verdict_accuracy": round(verdict_accuracy(items), 4),
        "per_type_recall": {k: round(v, 4) for k, v in per_type_recall(items).items()},
        "latency_ms_p50": round(_pct(lat, 0.5), 1),
        "latency_ms_p95": round(_pct(lat, 0.95), 1),
        "cost_usd_per_sketch": round(sum(it.cost_usd for it in items) / len(items), 5)
        if items
        else 0.0,
        "questions_per_sketch": round(sum(it.questions for it in items) / len(items), 3)
        if items
        else 0.0,
    }


# ------------------------------------------------------------------ statistics


def paired_bootstrap(
    a: Sequence[ItemResult],
    b: Sequence[ItemResult],
    metric: Callable[[Sequence[ItemResult]], float],
    n: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """95% CI of metric(a) - metric(b), resampling sketches jointly (paired by sketch_id)."""
    bi = {it.sketch_id: it for it in b}
    pairs = [(it, bi[it.sketch_id]) for it in a if it.sketch_id in bi]
    if not pairs:
        raise ValueError("no paired sketches")
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        diffs.append(metric([x for x, _ in sample]) - metric([y for _, y in sample]))
    point = metric([x for x, _ in pairs]) - metric([y for _, y in pairs])
    return {"diff": point, "ci_low": _pct(diffs, 0.025), "ci_high": _pct(diffs, 0.975)}


def mcnemar_one_sided(
    a: Sequence[ItemResult], b: Sequence[ItemResult], etype: str
) -> dict[str, float]:
    """Exact one-sided McNemar on per-instance detection of gold pairs of `etype` (A > B)."""
    bi = {it.sketch_id: it for it in b}
    only_a = only_b = 0
    for it in a:
        other = bi.get(it.sketch_id)
        if other is None:
            continue
        for pair in it.gold:
            if pair[0] != etype:
                continue
            da = it.pred is not None and pair in it.pred
            db = other.pred is not None and pair in other.pred
            only_a += da and not db
            only_b += db and not da
    m = only_a + only_b
    p = sum(math.comb(m, k) for k in range(only_a, m + 1)) / 2**m if m else 1.0
    return {"only_a": only_a, "only_b": only_b, "p_one_sided": p}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm-Bonferroni: which hypotheses are rejected at family-wise level alpha."""
    order = sorted(pvalues.items(), key=lambda kv: kv[1])
    out: dict[str, bool] = {}
    still = True
    for i, (name, p) in enumerate(order):
        still = still and p <= alpha / (len(order) - i)
        out[name] = still
    return out


__all__ = [
    "ItemResult",
    "Pair",
    "any_hallucination_rate",
    "coverage",
    "error_type",
    "hallucination_rate",
    "holm",
    "mcnemar_one_sided",
    "micro_f1",
    "paired_bootstrap",
    "per_type_recall",
    "risk_coverage",
    "selective_micro_f1",
    "summarize",
    "type_f1",
    "verdict_accuracy",
]
