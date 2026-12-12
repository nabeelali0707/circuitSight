"""D-CS variant generator (docs/11 §2.1): base circuits x planted errors -> drawing assignments.

Each variant gets a folder `eval/datasets/dcs/<variant_id>/` with:
  netlist.json  ground-truth Netlist (what the drawer must draw)
  errors.json   gold (error_type, component) pairs
  claims.json   the claim the drawer writes next to the circuit (may be empty)
  meta.json     base, planted error, values, drawing instructions
Photos are added later as `photo_<drawer>_<light>.jpg` (one folder can hold several drawers).

Gold labels come from the generator netlist, never from the photo: we run the deterministic
checker on the ground-truth netlist and keep the scored error types. The generator ASSERTS that
the planted error appears with the planted component, so a checker bug cannot silently become
a label bug. Consequences that are physically true (e.g. no current when two equal cells oppose)
stay in the gold set.

    uv run python -m eval.datasets.generate --out eval/datasets/dcs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "api"))

from app.schemas import Netlist  # noqa: E402
from app.sim import simulate  # noqa: E402
from app.sim.builder import build  # noqa: E402
from app.sim.checks import run_checks  # noqa: E402
from app.sim.claims import parse_claim  # noqa: E402

from eval.score import error_type  # noqa: E402

SCORED_TYPES = frozenset({"C03", "C04", "C05", "C06", "C07", "C08", "C10", "K01", "K02", "K03"})
GND = ("G1", "ground", None, "N0")
Spec = tuple[Any, ...]


@dataclass
class Base:
    name: str
    specs: list[Spec]
    extra: dict[str, dict[str, Any]] = field(default_factory=dict)  # per-component kwargs
    leds: list[str] = field(default_factory=list)  # reversible diodes/LEDs
    limiter: dict[str, str] = field(default_factory=dict)  # LED -> its series resistor
    bypassable: list[str] = field(default_factory=list)  # parts whose bypass is a clean C07
    source: str = "V1"
    second_cell: str | None = None  # for C08
    pol_cap: str | None = None  # for C10
    probe: str | None = None  # component whose voltage a K01 claim names
    lit: str | None = None  # LED for K03 claims


def _bases() -> list[Base]:
    out: list[Base] = []
    for v, r in ((9, 470), (5, 150), (12, 680)):
        out.append(
            Base(
                f"led_r_{v}v",
                [
                    ("V1", "battery", v, "N1", "N0"),
                    ("R1", "resistor", r, "N1", "N2"),
                    ("D1", "led", None, "N2", "N0"),
                    GND,
                ],
                leds=["D1"],
                limiter={"D1": "R1"},
                probe="R1",
                lit="D1",
            )
        )
    for v, r1, r2 in ((9, 1000, 2000), (12, 4700, 4700), (6, 1000, 1000)):
        out.append(
            Base(
                f"divider_{v}v_{r1}_{r2}",
                [
                    ("V1", "battery", v, "N1", "N0"),
                    ("R1", "resistor", r1, "N1", "N2"),
                    ("R2", "resistor", r2, "N2", "N0"),
                    GND,
                ],
                bypassable=["R1", "R2"],
                probe="R2",
            )
        )
    for v, r in ((9, 330), (6, 220)):
        out.append(
            Base(
                f"two_leds_parallel_{v}v",
                [
                    ("V1", "battery", v, "N1", "N0"),
                    ("R1", "resistor", r, "N1", "N2"),
                    ("D1", "led", None, "N2", "N0"),
                    ("R2", "resistor", r, "N1", "N3"),
                    ("D2", "led", None, "N3", "N0"),
                    GND,
                ],
                leds=["D1", "D2"],
                limiter={"D1": "R1", "D2": "R2"},
                lit="D2",
            )
        )
    for v in (6, 12):
        out.append(
            Base(
                f"series_lamps_{v}v",
                [
                    ("V1", "battery", v, "N1", "N0"),
                    ("LMP1", "lamp", None, "N1", "N2"),
                    ("LMP2", "lamp", None, "N2", "N0"),
                    GND,
                ],
                bypassable=["LMP1", "LMP2"],
                probe="LMP2",
            )
        )
    out.append(
        Base(
            "switch_lamp_6v",
            [
                ("V1", "battery", 6, "N1", "N0"),
                ("S1", "switch_closed", None, "N1", "N2"),
                ("LMP1", "lamp", 100, "N2", "N3"),  # drawn value: R1's voltage depends on it
                ("R1", "resistor", 100, "N3", "N0"),
                GND,
            ],
            bypassable=["LMP1"],
            probe="R1",
        )
    )
    for v in (9, 12):
        out.append(
            Base(
                f"mixed_series_parallel_{v}v",
                [
                    ("V1", "battery", v, "N1", "N0"),
                    ("R1", "resistor", 1000, "N1", "N2"),
                    ("R2", "resistor", 2000, "N2", "N0"),
                    ("R3", "resistor", 2000, "N2", "N0"),
                    GND,
                ],
                bypassable=["R1"],
                probe="R2",
            )
        )
    out.append(
        Base(
            "two_cells_led",
            [
                ("V1", "battery", 1.5, "N1", "N2"),
                ("V2", "battery", 3, "N2", "N0"),
                ("R1", "resistor", 100, "N1", "N3"),
                ("D1", "led", None, "N3", "N0"),
                GND,
            ],
            leds=["D1"],
            limiter={"D1": "R1"},
            second_cell="V2",
            lit="D1",
        )
    )
    out.append(
        Base(
            "two_cells_lamp",
            [
                ("V1", "battery", 1.5, "N1", "N2"),
                ("V2", "battery", 1.5, "N2", "N0"),
                ("LMP1", "lamp", None, "N1", "N0"),
                GND,
            ],
            second_cell="V2",
            probe="LMP1",
        )
    )
    out.append(
        Base(
            "divider_with_cap",
            [
                ("V1", "battery", 9, "N1", "N0"),
                ("R1", "resistor", 1000, "N1", "N2"),
                ("R2", "resistor", 1000, "N2", "N0"),
                ("C1", "capacitor", 1e-4, "N2", "N0"),
                GND,
            ],
            extra={"C1": {"polarized": True}},
            pol_cap="C1",
            bypassable=["R1"],
            probe="R2",
        )
    )
    out.append(
        Base(
            "diode_resistor_5v",
            [
                ("V1", "battery", 5, "N1", "N0"),
                ("D1", "diode", None, "N1", "N2"),
                ("R1", "resistor", 1000, "N2", "N0"),
                GND,
            ],
            leds=["D1"],
            probe="R1",
        )
    )
    return out


# ------------------------------------------------------------------ mutations


def _replace(specs: list[Spec], cid: str, fn: Callable[[Spec], Spec | None]) -> list[Spec]:
    out = []
    for s in specs:
        if s[0] == cid:
            new = fn(s)
            if new is not None:
                out.append(new)
        else:
            out.append(s)
    return out


def _rename_net(specs: list[Spec], old: str, new: str) -> list[Spec]:
    return [tuple(new if (i >= 3 and x == old) else x for i, x in enumerate(s)) for s in specs]


def _flip(s: Spec) -> Spec:
    return (s[0], s[1], s[2], s[4], s[3])


@dataclass
class Variant:
    vid: str
    base: str
    planted: str  # check prefix or "none"
    planted_component: str | None
    specs: list[Spec]
    extra: dict[str, dict[str, Any]]
    claims: list[str]
    instruction: str


def variants(base: Base) -> list[Variant]:
    b = base
    vs = [Variant(f"{b.name}__ok", b.name, "none", None, b.specs, b.extra, [], "Draw as given.")]
    for d in b.leds:
        vs.append(
            Variant(
                f"{b.name}__C04_{d}",
                b.name,
                "C04",
                d,
                _replace(b.specs, d, _flip),
                b.extra,
                [],
                f"Draw {d} pointing the other way.",
            )
        )
    for d, r in b.limiter.items():
        spec = next(s for s in b.specs if s[0] == r)
        merged = _rename_net(_replace(b.specs, r, lambda s: None), spec[4], spec[3])
        vs.append(
            Variant(
                f"{b.name}__C05_{d}",
                b.name,
                "C05",
                d,
                merged,
                b.extra,
                [],
                f"Leave out {r}; wire {d} straight to the source.",
            )
        )
    src = next(s for s in b.specs if s[0] == b.source)
    vs.append(
        Variant(
            f"{b.name}__C03_{b.source}",
            b.name,
            "C03",
            b.source,
            _rename_net(b.specs, src[3], src[4]),
            b.extra,
            [],
            f"Add a bare wire straight across {b.source}.",
        )
    )
    # open circuit: cut the wire at the source's + terminal
    vs.append(
        Variant(
            f"{b.name}__C06_{b.source}",
            b.name,
            "C06",
            b.source,
            _replace(b.specs, b.source, lambda s: (s[0], s[1], s[2], "NX", s[4])),
            b.extra,
            [],
            f"Leave a gap in the wire at the + side of {b.source}.",
        )
    )
    for c in b.bypassable:
        spec = next(s for s in b.specs if s[0] == c)
        # a bypass wire joins both ends of c: its two nets become one
        vs.append(
            Variant(
                f"{b.name}__C07_{c}",
                b.name,
                "C07",
                c,
                _rename_net(b.specs, spec[4], spec[3]),
                b.extra,
                [],
                f"Draw a wire alongside {c}, joining both its ends.",
            )
        )
    if b.second_cell:
        vs.append(
            Variant(
                f"{b.name}__C08_{b.second_cell}",
                b.name,
                "C08",
                b.second_cell,
                _replace(b.specs, b.second_cell, _flip),
                b.extra,
                [],
                f"Draw {b.second_cell} the other way round.",
            )
        )
    if b.pol_cap:
        vs.append(
            Variant(
                f"{b.name}__C10_{b.pol_cap}",
                b.name,
                "C10",
                b.pol_cap,
                _replace(b.specs, b.pol_cap, _flip),
                b.extra,
                [],
                f"Draw {b.pol_cap} with + and - swapped.",
            )
        )
    return vs


def _netlist(v: Variant) -> Netlist:
    return build(v.specs, **v.extra)  # type: ignore[arg-type]


def add_claim_variants(v: Variant, b: Base) -> list[Variant]:
    """Wrong-claim variants on the correct circuit (K01 voltage, K03 LED state)."""
    if v.planted != "none":
        return []
    nl = _netlist(v)
    sim = simulate(nl)
    out = []
    if b.probe:
        comp = nl.component(b.probe)
        tn = nl.terminal_net()
        na, nb = (tn.get(t.id) for t in comp.terminals)
        true_v = abs(sim.node_v.get(na or "", 0.0) - sim.node_v.get(nb or "", 0.0))
        wrong = round(true_v * 1.5 + 1.0, 1)
        out.append(
            Variant(
                f"{b.name}__K01_{b.probe}",
                b.name,
                "K01",
                b.probe,
                v.specs,
                v.extra,
                [f"V({b.probe}) = {wrong:g} V"],
                f"Write the claim 'V across {b.probe} = {wrong:g} V'.",
            )
        )
        out.append(
            Variant(
                f"{b.name}__okclaim_{b.probe}",
                b.name,
                "none",
                None,
                v.specs,
                v.extra,
                [f"V({b.probe}) = {round(true_v, 2):g} V"],
                f"Write the claim 'V across {b.probe} = {round(true_v, 2):g} V'.",
            )
        )
    if b.lit:
        out.append(
            Variant(
                f"{b.name}__K03_{b.lit}",
                b.name,
                "K03",
                b.lit,
                v.specs,
                v.extra,
                [f"{b.lit} is off"],
                f"Write the claim '{b.lit} is off'.",
            )
        )
    return out


def gold_pairs(v: Variant) -> list[list[str]]:
    nl = _netlist(v)
    claims = [parse_claim(c) for c in v.claims]
    vs = run_checks(nl, simulate(nl), claims)
    pairs = sorted(
        {
            (error_type(x.check_id), c)
            for x in vs
            for c in (x.components or [""])
            if error_type(x.check_id) in SCORED_TYPES
        }
    )
    if v.planted != "none":
        planted = (v.planted, v.planted_component)
        if planted not in pairs:
            raise AssertionError(f"{v.vid}: planted {planted} not found by the checker: {pairs}")
    return [list(p) for p in pairs]


def generate(out_dir: Path) -> list[dict[str, Any]]:
    os.environ.setdefault("NGSPICE_BIN", "no-ngspice-here")  # deterministic MNA labels
    rows = []
    for b in _bases():
        for v in variants(b) + add_claim_variants(variants(b)[0], b):
            folder = out_dir / v.vid
            folder.mkdir(parents=True, exist_ok=True)
            nl = _netlist(v)
            gold = gold_pairs(v)
            (folder / "netlist.json").write_text(nl.model_dump_json(indent=1), encoding="utf-8")
            (folder / "errors.json").write_text(json.dumps(gold), encoding="utf-8")
            (folder / "claims.json").write_text(json.dumps(v.claims), encoding="utf-8")
            meta = {
                "base": v.base,
                "planted": v.planted,
                "planted_component": v.planted_component,
                "instruction": v.instruction,
            }
            (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            rows.append(
                {"id": v.vid, **meta, "gold": gold, "claims": v.claims, "circuit": describe(nl)}
            )
    write_assignments(rows, out_dir)
    return rows


def describe(nl: Netlist) -> str:
    """One line per component: what to draw between which nodes (for drawers)."""
    tn = nl.terminal_net()
    lines = []
    for c in nl.components:
        ends = ", ".join(f"{t.role}->{tn.get(t.id, '(open)')}" for t in c.terminals)
        val = f" {c.value_si:g}" if c.value_si is not None else ""
        lines.append(f"{c.id} ({c.kind}{val}): {ends}")
    return "; ".join(lines)


def write_assignments(rows: list[dict[str, Any]], out_dir: Path) -> None:
    md = [
        "# D-CS drawing assignments",
        "",
        "Generated by `eval/datasets/generate.py`; do not edit by hand. Draw each variant on",
        "paper in your own style, write the values and the claim (if any) next to it, then",
        "photograph it twice: good light and indoor/phone shadow. Save photos in the variant",
        "folder as `photo_<drawer>_<good|shadow>.jpg` (drawer = a pseudonymous code, never a",
        "name). Photos are not committed (.gitignore).",
        "",
        "| Variant | Instruction | Claim | Circuit (component: terminal->node) |",
        "|---|---|---|---|",
    ]
    for r in rows:
        claim = "; ".join(r["claims"]) or "-"
        md.append(f"| `{r['id']}` | {r['instruction']} | {claim} | {r['circuit']} |")
    (out_dir / "ASSIGNMENTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="eval/datasets/dcs")
    args = ap.parse_args()
    rows = generate(Path(args.out))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["planted"]] = counts.get(r["planted"], 0) + 1
    print(f"{len(rows)} variants -> {args.out}")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")


if __name__ == "__main__":
    main()
