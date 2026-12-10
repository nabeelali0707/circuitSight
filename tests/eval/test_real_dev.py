"""B6 scorer: what counts as the same netlist (eval/real_dev.py)."""

from __future__ import annotations

from eval import real_dev as rd

Net = list[tuple[str, str, str]]


def loop(
    diode_roles: tuple[str, str] = ("anode", "cathode"), r_roles: tuple[str, str] = ("a", "b")
) -> list[Net]:
    return [
        [("V1", "battery", "pos"), ("D1", "led", diode_roles[0])],
        [("D1", "led", diode_roles[1]), ("R1", "resistor", r_roles[0])],
        [("R1", "resistor", r_roles[1]), ("V1", "battery", "neg")],
    ]


def same(a: list[Net], b: list[Net], relaxed: bool = False) -> bool:
    return rd.same(rd.graph(a, relaxed), rd.graph(b, relaxed))


def test_identical_netlists_match() -> None:
    assert same(loop(), loop())


def test_reversed_led_is_not_the_same_circuit() -> None:
    assert not same(loop(), loop(diode_roles=("cathode", "anode")))


def test_swapping_the_ends_of_a_resistor_does_not_matter() -> None:
    swapped = [
        [("V1", "battery", "pos"), ("D1", "led", "anode")],
        [("D1", "led", "cathode"), ("R1", "resistor", "b")],
        [("R1", "resistor", "a"), ("V1", "battery", "neg")],
    ]
    assert same(loop(), swapped)


def test_renaming_components_does_not_matter() -> None:
    renamed = [[(c.replace("R1", "R7"), k, r) for c, k, r in net] for net in loop()]
    assert same(loop(), renamed)


def test_a_missing_or_merged_net_is_different() -> None:
    assert not same(loop(), loop()[:2])
    merged = [loop()[0] + loop()[1], loop()[2]]
    assert not same(loop(), merged)


def test_shorted_component_is_different_from_a_series_one() -> None:
    shorted = [
        [("V1", "battery", "pos"), ("D1", "led", "anode"), ("D1", "led", "cathode")],
        [("R1", "resistor", "a"), ("R1", "resistor", "b"), ("V1", "battery", "neg")],
    ]
    assert not same(loop(), shorted)


def test_relaxed_matching_merges_source_and_capacitor_families() -> None:
    a: list[Net] = [[("V1", "battery", "pos"), ("C1", "capacitor_polarized", "a")]]
    b: list[Net] = [[("V1", "dc_source", "pos"), ("C1", "capacitor", "a")]]
    assert not same(a, b) and same(a, b, relaxed=True)


def test_pair_f1() -> None:
    ids = {"V1": "V1", "D1": "D1", "R1": "R1"}
    gold = rd.pair_set(loop(), ids)
    assert rd.prf(gold, gold) == 1.0
    assert rd.prf(set(), gold) == 0.0
    half = set(list(gold)[:2])
    assert 0.0 < rd.prf(half, gold) < 1.0


def test_iou() -> None:
    assert rd.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert rd.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
