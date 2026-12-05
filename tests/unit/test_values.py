import pytest

from app.sim.values import (
    ParsedValue,
    ValueParseError,
    parse_si,
    parse_value,
    try_parse_si,
    unit_for_kind,
)


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [
        ("4k7", 4700.0, None),
        ("4.7kΩ", 4700.0, "ohm"),
        ("4.7 k Ω", 4700.0, "ohm"),
        ("470R", 470.0, "ohm"),
        ("4R7", 4.7, "ohm"),
        ("2M2", 2.2e6, None),
        ("1M", 1e6, None),
        ("1meg", 1e6, None),
        ("1MEG", 1e6, None),
        ("9 V", 9.0, "V"),
        ("9v", 9.0, "V"),
        ("20mA", 0.02, "A"),
        ("0.02 A", 0.02, "A"),
        ("100nF", 1e-7, "F"),
        ("1u", 1e-6, None),
        ("10µF", 1e-5, "F"),
        ("220Ω", 220.0, "ohm"),
        ("220 ohms", 220.0, "ohm"),
        ("10ohm", 10.0, "ohm"),
        ("1e3", 1000.0, None),
        (".5mA", 0.0005, "A"),
        ("1n5", 1.5e-9, None),
        ("3 volts", 3.0, "V"),
        ("2W", 2.0, "W"),
        ("5 amps", 5.0, "A"),
        ("1G", 1e9, None),
        ("47pF", 47e-12, "F"),
        ("1k5Ω", 1500.0, "ohm"),
        ("4R7Ω", 4.7, "ohm"),
    ],
)
def test_parse_value_table(text: str, value: float, unit: str | None) -> None:
    pv = parse_value(text)
    assert pv == ParsedValue(pytest.approx(value), unit)  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["", "   ", "abc", "k4", "4kk", "4R7V", "--1"])
def test_parse_value_rejects(text: str) -> None:
    with pytest.raises(ValueParseError):
        parse_value(text)


def test_parse_value_rejects_non_string() -> None:
    with pytest.raises(ValueParseError):
        parse_value(None)  # type: ignore[arg-type]


def test_parse_si_unit_check() -> None:
    assert parse_si("9V", "V") == 9.0
    assert parse_si("9", "V") == 9.0
    with pytest.raises(ValueParseError):
        parse_si("9V", "ohm")


def test_try_parse_si() -> None:
    assert try_parse_si(None) is None
    assert try_parse_si("garbage") is None
    assert try_parse_si("1k", "ohm") == 1000.0


def test_unit_for_kind() -> None:
    assert unit_for_kind("resistor") == "ohm"
    assert unit_for_kind("battery") == "V"
    assert unit_for_kind("led") is None
