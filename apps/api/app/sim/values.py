"""Parse component values written on sketches into SI floats.

Handles "4k7", "4.7kΩ", "470R", "2M2", "9 V", "20mA", "100nF", "1meg", "0.02 A", "4R7", "1e3".
Spec: CLAUDE.md (Units) and docs/14 (table-driven tests, 100% branch coverage).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Unit = Literal["ohm", "V", "A", "F", "W"]

_PREFIX: dict[str, float] = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "meg": 1e6,
    "G": 1e9,
}

_UNIT_ALIASES: dict[str, Unit] = {
    "ohm": "ohm",
    "ohms": "ohm",
    "r": "ohm",
    "v": "V",
    "volt": "V",
    "volts": "V",
    "a": "A",
    "amp": "A",
    "amps": "A",
    "f": "F",
    "w": "W",
}

_UNIT_RE = r"(?P<unit>ohms?|volts?|amps?|[RVvAaFfWw])?"
_PREFIX_RE = r"(?P<prefix>meg|MEG|Meg|[pnumkKMG])?"

# 4k7, 2M2, 4R7, 1n5 (multiplier letter used as the decimal point)
_INFIX = re.compile(r"^(?P<int>\d+)(?P<mult>[pnumkKMGR])(?P<frac>\d+)" + _UNIT_RE + r"$")
# 4.7k, 470, .5mA, 1e3, 9V, 1meg
_PLAIN = re.compile(
    r"^(?P<num>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)" + _PREFIX_RE + _UNIT_RE + r"$"
)


class ValueParseError(ValueError):
    """Raised when a value string cannot be parsed."""


@dataclass(frozen=True)
class ParsedValue:
    value: float
    unit: Unit | None


def _normalize(text: str) -> str:
    s = text.strip()
    s = s.replace("µ", "u").replace("μ", "u")
    s = s.replace("Ω", "ohm").replace("ω", "ohm").replace("Ω", "ohm")
    s = re.sub(r"\s+", "", s)
    return s


def _unit(raw: str | None) -> Unit | None:
    if raw is None:
        return None
    return _UNIT_ALIASES[raw.lower()]


def parse_value(text: str) -> ParsedValue:
    """Parse a handwritten value into an SI float and an optional unit."""
    if not isinstance(text, str) or not text.strip():
        raise ValueParseError("empty value")
    s = _normalize(text)

    m = _INFIX.match(s)
    if m:
        mult_letter = m.group("mult")
        mult = 1.0 if mult_letter == "R" else _PREFIX[mult_letter]
        number = float(f"{m.group('int')}.{m.group('frac')}")
        unit = _unit(m.group("unit"))
        if mult_letter == "R":
            if unit not in (None, "ohm"):
                raise ValueParseError(f"'R' decimal point only valid for resistance: {text!r}")
            unit = "ohm"
        return ParsedValue(number * mult, unit)

    m = _PLAIN.match(s)
    if m:
        prefix = m.group("prefix")
        mult = (
            _PREFIX[prefix.lower()]
            if prefix and prefix.lower() == "meg"
            else (_PREFIX[prefix] if prefix else 1.0)
        )
        return ParsedValue(float(m.group("num")) * mult, _unit(m.group("unit")))

    raise ValueParseError(f"cannot parse value {text!r}")


def parse_si(text: str, expect: Unit | None = None) -> float:
    """Parse and, if `expect` is given, require a compatible (or absent) unit."""
    pv = parse_value(text)
    if expect is not None and pv.unit is not None and pv.unit != expect:
        raise ValueParseError(f"expected unit {expect}, got {pv.unit} in {text!r}")
    return pv.value


def try_parse_si(text: str | None, expect: Unit | None = None) -> float | None:
    if text is None:
        return None
    try:
        return parse_si(text, expect)
    except ValueParseError:
        return None


_KIND_UNIT: dict[str, Unit] = {
    "resistor": "ohm",
    "lamp": "ohm",
    "battery": "V",
    "dc_source": "V",
    "capacitor": "F",
}


def unit_for_kind(kind: str) -> Unit | None:
    return _KIND_UNIT.get(kind)
