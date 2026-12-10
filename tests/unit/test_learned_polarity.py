"""Learned polarity vote (B3, ADR-0015): decision rule, wrapper, and wiring."""

from __future__ import annotations

import numpy as np
from app.perception.learned_polarity import LearnedPolarity
from app.perception.polarity import Vote, assign_terminals, decide
from app.schemas import Component

GEO_ONLY = 0.9
ACC = 0.8


def _d(votes: list[Vote]):
    return decide(votes, ACC, GEO_ONLY, 0.9)


def test_confident_learned_vote_decides_alone() -> None:
    assert _d([Vote("geometry", "unsure", 0.0), Vote("learned", "left", 0.95)])[0] == "left"


def test_learned_vote_below_its_threshold_falls_back_to_the_old_rule() -> None:
    # geometry alone is accepted at 0.9; a weak learned vote must not change that
    assert _d([Vote("geometry", "right", 0.95), Vote("learned", "left", 0.7)])[0] == "right"
    assert _d([Vote("geometry", "unsure", 0.0), Vote("learned", "left", 0.7)])[0] == "unsure"


def test_disagreement_with_an_accepted_vote_becomes_a_question() -> None:
    assert _d([Vote("geometry", "right", 0.95), Vote("learned", "left", 0.97)])[0] == "unsure"
    assert _d([Vote("geometry", "left", 0.95), Vote("learned", "left", 0.97)])[0] == "left"


def test_a_weak_geometry_vote_does_not_veto_the_learned_vote() -> None:
    assert _d([Vote("geometry", "right", 0.4), Vote("learned", "left", 0.97)])[0] == "left"


def test_learned_vote_agrees_with_two_vlm_votes_and_conflicts_with_them() -> None:
    vlm = [Vote("vlm_a", "right", 0.9), Vote("vlm_b", "right", 0.9)]
    base = Vote("geometry", "unsure", 0.0)
    assert _d([base, *vlm, Vote("learned", "right", 0.95)])[0] == "right"
    assert _d([base, *vlm, Vote("learned", "left", 0.95)])[0] == "unsure"


def test_decide_without_a_learned_vote_is_unchanged() -> None:
    assert decide([Vote("geometry", "right", 0.95)], ACC, GEO_ONLY)[0] == "right"
    assert decide([Vote("geometry", "right", 0.5)], ACC, GEO_ONLY)[0] == "unsure"


class FakeSession:
    def __init__(self, logits_asdrawn: list[float], logits_mirrored: list[float]) -> None:
        self.out = np.array([logits_asdrawn, logits_mirrored], np.float32)

    def get_inputs(self):  # noqa: ANN201
        class _I:
            name = "x"

        return [_I()]

    def run(self, _o, feed):  # noqa: ANN001, ANN201
        assert feed["x"].shape == (2, 3, 64, 64)
        return [self.out]


def test_wrapper_averages_the_crop_with_its_mirror_image() -> None:
    crop = np.full((30, 50, 3), 200, np.uint8)
    # as drawn: strongly "right"; mirrored: strongly "left" -> mirrored answer maps back to right
    lp = LearnedPolarity(FakeSession([0.0, 4.0], [4.0, 0.0]), 64, "t")
    side, conf = lp.read(crop)
    assert side == "right" and conf > 0.95
    lp = LearnedPolarity(FakeSession([4.0, 0.0], [0.0, 4.0]), 64, "t")
    assert lp.read(crop)[0] == "left"
    # the two readings contradict each other: confidence collapses toward 0.5
    lp = LearnedPolarity(FakeSession([0.0, 4.0], [0.0, 4.0]), 64, "t")
    assert lp.read(crop)[1] < 0.6


def test_empty_crop_is_unsure() -> None:
    assert LearnedPolarity(FakeSession([0, 0], [0, 0]), 64, "t").read(
        np.zeros((0, 5, 3), np.uint8)
    ) == (
        "unsure",
        0.0,
    )


class Stub:
    def __init__(self, side: str, conf: float) -> None:
        self.side, self.conf, self.calls = side, conf, 0

    def read(self, crop):  # noqa: ANN001, ANN201
        self.calls += 1
        return self.side, self.conf


def _led_scene():
    ink = np.zeros((120, 200), bool)
    ink[58:62, 20:180] = True  # a horizontal wire through the symbol: geometry cannot settle it
    rgb = np.full((120, 200, 3), 255, np.uint8)
    comp = Component(id="D1", kind="led", bbox=(70.0, 40.0, 130.0, 80.0))
    return comp, ink, rgb


def test_assign_terminals_uses_the_learned_vote_and_asks_when_it_is_unsure() -> None:
    comp, ink, rgb = _led_scene()
    stub = Stub("right", 0.97)
    res = assign_terminals([comp], ink, rgb, None, learned=stub)
    assert stub.calls == 1 and not res.ambiguities
    assert res.components[0].polarity == "a_to_b"
    assert [v.source for v in res.votes["D1"]] == ["geometry", "learned"]
    res = assign_terminals([comp], ink, rgb, None, learned=Stub("right", 0.6))
    assert [a.kind for a in res.ambiguities] == ["polarity"]  # weak: ask, never pick


def test_learned_vote_flips_the_terminal_roles() -> None:
    comp, ink, rgb = _led_scene()
    right = assign_terminals([comp], ink, rgb, None, learned=Stub("right", 0.97)).components[0]
    left = assign_terminals([comp], ink, rgb, None, learned=Stub("left", 0.97)).components[0]
    assert {t.role for t in right.terminals} == {t.role for t in left.terminals}
    assert right.terminals[0].role != left.terminals[0].role  # the cathode moved to the other end


def test_non_polarized_symbols_never_reach_the_learned_model() -> None:
    ink = np.zeros((100, 200), bool)
    rgb = np.full((100, 200, 3), 255, np.uint8)
    res = Component(id="R1", kind="resistor", bbox=(70.0, 40.0, 130.0, 60.0))
    stub = Stub("right", 0.99)
    assign_terminals([res], ink, rgb, None, learned=stub)
    assert stub.calls == 0
