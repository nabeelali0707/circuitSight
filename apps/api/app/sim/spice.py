"""Netlist -> SPICE deck -> `ngspice -b` -> SimResult, with MNA fallback. docs/06 §1, ADR-0003.

Uses the ngspice CLI in batch mode (never PySpice). The deck and log are returned so they can
be stored per submission for replay.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from app.config import components_cfg, thresholds
from app.schemas import Netlist, SimResult
from app.sim.elements import Circuit, Element, SimulationError, lower
from app.sim.mna import solve as mna_solve

_SPICE_PREFIX = {"R": "R", "V": "V", "D": "D"}
_LINE = re.compile(r"^\s*([@\w#\[\]().:-]+)\s*=\s*([-+0-9.eE]+)\s*$")


def ngspice_bin() -> str | None:
    name = os.environ.get("NGSPICE_BIN", "ngspice")
    return shutil.which(name)


def spice_name(e: Element) -> str:
    """SPICE element names must start with the element letter (R/V/D)."""
    prefix = _SPICE_PREFIX[e.kind]
    base = re.sub(r"[^A-Za-z0-9_]", "_", e.name)
    return base if base.upper().startswith(prefix) else f"{prefix}{base}"


def _node(net: str, ground: str) -> str:
    return "0" if net == ground else re.sub(r"[^A-Za-z0-9_]", "_", net)


def write_deck(circuit: Circuit, title: str = "circuitsight") -> str:
    models = components_cfg()["diode_models"]
    lines = [f"* {title}", ".options rshunt=1e12"]
    used_models: set[str] = set()
    probes: list[str] = []
    for e in circuit.elements:
        n1, n2 = _node(e.n_plus, circuit.ground), _node(e.n_minus, circuit.ground)
        name = spice_name(e)
        if e.kind == "R":
            lines.append(f"{name} {n1} {n2} {e.value:.12g}")
            probes.append(f"@{name.lower()}[i]")
        elif e.kind == "V":
            lines.append(f"{name} {n1} {n2} DC {e.value:.12g}")
            probes.append(f"{name.lower()}#branch")
        else:
            lines.append(f"{name} {n1} {n2} {e.model}")
            used_models.add(e.model)
            probes.append(f"@{name.lower()}[id]")
    for mname in sorted(used_models):
        lines.append(f".model {mname} {models[mname]['spice']}")
    lines += [".control", "op", "print all"]
    if probes:
        lines.append("print " + " ".join(probes))
    lines += [".endc", ".end", ""]
    return "\n".join(lines)


def parse_output(text: str) -> dict[str, float]:
    """Parse `name = value` lines from ngspice `print` output (keys lower-cased)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            try:
                out[m.group(1).lower()] = float(m.group(2))
            except ValueError:
                continue
    return out


def result_from_values(circuit: Circuit, values: dict[str, float], deck: str) -> SimResult:
    node_v: dict[str, float] = {}
    for net in circuit.nets:
        if net == circuit.ground:
            node_v[net] = 0.0
            continue
        key = f"v({_node(net, circuit.ground).lower()})"
        alt = _node(net, circuit.ground).lower()
        if key in values:
            node_v[net] = values[key]
        elif alt in values:
            node_v[net] = values[alt]
        else:
            # node not printed (e.g. only open parts attached): treat as floating at 0 V
            node_v[net] = 0.0
    branch_i: dict[str, float] = {}
    for e in circuit.elements:
        name = spice_name(e).lower()
        if e.kind == "V":
            key = f"{name}#branch"
            if key not in values:
                raise SimulationError(f"missing {key} in ngspice output")
            branch_i[e.name] = -values[key]  # SPICE: + -> - through source; delivered = -i
        elif e.kind == "R":
            key = f"@{name}[i]"
            branch_i[e.name] = (
                values[key] if key in values else (node_v[e.n_plus] - node_v[e.n_minus]) / e.value
            )
        else:
            key = f"@{name}[id]"
            if key not in values:
                raise SimulationError(f"missing {key} in ngspice output")
            branch_i[e.name] = values[key]
    for cid in circuit.open_components:
        branch_i.setdefault(cid, 0.0)
    return SimResult(
        ok=True,
        engine="ngspice",
        node_v=node_v,
        branch_i=branch_i,
        deck=deck,
        placeholder_values=list(circuit.placeholders),
        nominal_values=list(circuit.nominal),
    )


def run_ngspice(deck: str, timeout_s: float | None = None) -> str:
    binary = ngspice_bin()
    if binary is None:
        raise SimulationError("ngspice not installed")
    timeout = timeout_s if timeout_s is not None else float(thresholds()["spice_timeout_s"])
    with tempfile.TemporaryDirectory() as tmp:
        deck_path = Path(tmp) / "deck.cir"
        log_path = Path(tmp) / "out.log"
        deck_path.write_text(deck, encoding="utf-8")
        try:
            proc = subprocess.run(
                [binary, "-b", str(deck_path), "-o", str(log_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SimulationError("ngspice timed out") from exc
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        log += proc.stdout or ""
        if proc.returncode != 0 or "singular matrix" in log.lower():
            raise SimulationError(f"ngspice failed (rc={proc.returncode})")
        return log


def simulate(netlist: Netlist, engine: str | None = None) -> SimResult:
    """DC operating point. engine=None -> ngspice if available, else / on failure MNA."""
    try:
        circuit = lower(netlist)
    except SimulationError as exc:
        return SimResult(ok=False, engine="none", error=str(exc))

    if engine in (None, "ngspice") and ngspice_bin() is not None:
        deck = write_deck(circuit)
        try:
            for e in circuit.elements:
                if e.kind == "V" and e.n_plus == e.n_minus:
                    raise SimulationError(f"{e.name}: source terminals on the same net (short)")
            values = parse_output(run_ngspice(deck))
            return result_from_values(circuit, values, deck)
        except SimulationError as exc:
            if engine == "ngspice":
                return SimResult(ok=False, engine="ngspice", deck=deck, error=str(exc))
    elif engine == "ngspice":
        return SimResult(ok=False, engine="ngspice", error="ngspice not installed")

    try:
        res = mna_solve(circuit)
        res.deck = write_deck(circuit)
        return res
    except SimulationError as exc:
        return SimResult(ok=False, engine="none", error=str(exc))
