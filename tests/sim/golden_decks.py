"""Golden circuits with expected violations (docs/06 §7). Shared by check tests and MCP tests."""

from __future__ import annotations

from app.schemas import Netlist
from app.sim.builder import build

GND = ("G1", "ground", None, "N0")


def deck(name: str) -> Netlist:
    return GOLDEN[name][0]()


GOLDEN: dict[str, tuple] = {
    # ---------------- known-good: must yield zero violations ----------------
    "divider": (
        lambda: build(
            [
                ("V1", "battery", 9, "N1", "N0"),
                ("R1", "resistor", 1000, "N1", "N2"),
                ("R2", "resistor", 2000, "N2", "N0"),
                GND,
            ]
        ),
        set(),
    ),
    "led_ok": (
        lambda: build(
            [
                ("V1", "battery", 9, "N1", "N0"),
                ("R1", "resistor", 470, "N1", "N2"),
                ("D1", "led", None, "N2", "N0"),
                GND,
            ]
        ),
        set(),
    ),
    "parallel_lamps": (
        lambda: build(
            [
                ("V1", "battery", 6, "N1", "N0"),
                ("LMP1", "lamp", None, "N1", "N0"),
                ("LMP2", "lamp", None, "N1", "N0"),
                GND,
            ]
        ),
        set(),
    ),
    "series_aiding": (
        lambda: build(
            [
                ("V1", "battery", 1.5, "N1", "N2"),
                ("V2", "battery", 1.5, "N2", "N0"),
                ("R1", "resistor", 100, "N1", "N0"),
                GND,
            ]
        ),
        set(),
    ),
    "closed_switch_lamp": (
        lambda: build(
            [
                ("V1", "battery", 6, "N1", "N0"),
                ("S1", "switch_closed", None, "N1", "N2"),
                ("LMP1", "lamp", 60, "N2", "N0"),
                GND,
            ]
        ),
        set(),
    ),
    "diode_ok": (
        lambda: build(
            [
                ("V1", "battery", 5, "N1", "N0"),
                ("D1", "diode", None, "N1", "N2"),
                ("R1", "resistor", 1000, "N2", "N0"),
                GND,
            ]
        ),
        set(),
    ),
    # ---------------- planted errors ----------------
    "led_reversed": (
        lambda: build(
            [
                ("V1", "battery", 9, "N1", "N0"),
                ("R1", "resistor", 470, "N1", "N2"),
                ("D1", "led", None, "N0", "N2"),
                GND,
            ]
        ),
        {"C04_LED_REVERSED"},
    ),
    "led_no_resistor": (
        lambda: build([("V1", "battery", 9, "N1", "N0"), ("D1", "led", None, "N1", "N0"), GND]),
        {"C05_NO_CURRENT_LIMIT"},
    ),
    "battery_shorted_wire": (
        lambda: build([("V1", "battery", 9, "N1", "N1"), ("R1", "resistor", 100, "N1", "N1"), GND]),
        {"C03_SOURCE_SHORTED"},  # C07 for R1 is suppressed by C03
    ),
    "battery_shorted_switch": (
        lambda: build(
            [
                ("V1", "battery", 9, "N1", "N0"),
                ("S1", "switch_closed", None, "N1", "N0"),
                ("R1", "resistor", 100, "N1", "N0"),
                GND,
            ]
        ),
        {"C03_SOURCE_SHORTED"},
    ),
    "open_switch": (
        lambda: build(
            [
                ("V1", "battery", 6, "N1", "N0"),
                ("S1", "switch_open", None, "N1", "N2"),
                ("LMP1", "lamp", None, "N2", "N0"),
                GND,
            ]
        ),
        {"C06_OPEN_CIRCUIT"},
    ),
    "lamp_bypassed": (
        lambda: build(
            [
                ("V1", "battery", 6, "N1", "N0"),
                ("R1", "resistor", 100, "N1", "N2"),
                ("LMP1", "lamp", None, "N2", "N2"),
                ("R2", "resistor", 100, "N2", "N0"),
                GND,
            ]
        ),
        {"C07_COMPONENT_SHORTED"},
    ),
    "series_opposing": (
        lambda: build(
            [
                ("V1", "battery", 1.5, "N1", "N2"),
                ("V2", "battery", 1.5, "N0", "N2"),
                ("R1", "resistor", 100, "N1", "N0"),
                GND,
            ]
        ),
        # opposing equal sources -> also no current -> C06 for both
        {"C08_SOURCES_OPPOSING", "C06_OPEN_CIRCUIT"},
    ),
    "floating_resistor_end": (
        lambda: build(
            [
                ("V1", "battery", 9, "N1", "N0"),
                ("R1", "resistor", 1000, "N1", "N0"),
                ("R2", "resistor", 1000, "N1", "N3"),
                GND,
            ]
        ),
        {"C01_FLOATING_NODE"},
    ),
    "no_ground": (
        lambda: build([("V1", "battery", 9, "N1", "N0"), ("R1", "resistor", 1000, "N1", "N0")]),
        {"C02_NO_GROUND_SYMBOL"},
    ),
    "polarized_cap_reversed": (
        lambda: build(
            [
                ("V1", "battery", 9, "N1", "N0"),
                ("R1", "resistor", 1000, "N1", "N0"),
                ("C1", "capacitor", 1e-6, "N0", "N1"),
                GND,
            ],
            C1={"polarized": True},
        ),
        {"C10_POLARIZED_CAP_REVERSED"},
    ),
}
