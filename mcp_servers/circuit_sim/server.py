"""circuit-sim MCP server: "circuit truth as a tool" (docs/08 §1).

Never sees images; deterministic and cheap. Run: uv run python -m mcp_servers.circuit_sim.server
"""

from __future__ import annotations

from typing import Any, Literal

from app.config import checks_catalogue, skills
from app.schemas import Netlist, SimResult, Violation
from app.sim import CheckContext, run_checks, simulate
from app.sim.claims import parse_claims
from app.sim.edits import Edit, EditError, apply_edit, delta
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

import mcp_servers  # noqa: F401  (path setup)

mcp = MCPServer("circuit-sim")


class CheckResult(BaseModel):
    violations: list[Violation]
    sim: SimResult
    skipped_checks: dict[str, str] = Field(default_factory=dict)


class CounterfactualResult(BaseModel):
    before: SimResult
    after: SimResult
    delta: dict[str, dict[str, float]]


class ToolFailure(ToolError):
    """Structured, client-visible tool error (never a crash)."""


def _validate_refs(netlist: Netlist) -> None:
    term_ids = {t.id for c in netlist.components for t in c.terminals}
    for n in netlist.nets:
        unknown = set(n.terminals) - term_ids
        if unknown:
            raise ToolFailure(f"net {n.id} references unknown terminals {sorted(unknown)}")


@mcp.tool()
def simulate_netlist(
    netlist: Netlist, engine: Literal["ngspice", "mna"] | None = None
) -> SimResult:
    """DC operating point of a circuit netlist (ngspice, MNA fallback)."""
    _validate_refs(netlist)
    return simulate(netlist, engine=engine)


@mcp.tool()
def check_circuit(
    netlist: Netlist,
    claims: list[str] | None = None,
    labels: dict[str, str] | None = None,
) -> CheckResult:
    """Simulate a DC circuit netlist and return rule violations with evidence.

    Violations are the ONLY problems that exist; explain nothing beyond them.
    `claims` are student statements such as "V(R2)=4V" or "LED is on".
    `labels` map node labels to net ids, e.g. {"out": "N2"}.
    """
    _validate_refs(netlist)
    sim = simulate(netlist)
    ctx = CheckContext()
    vs = run_checks(netlist, sim, parse_claims(claims or []), ctx, labels)
    return CheckResult(violations=vs, sim=sim, skipped_checks=ctx.skipped)


@mcp.tool()
def counterfactual(netlist: Netlist, edit: Edit) -> CounterfactualResult:
    """Re-simulate with one edit (flip / remove / set_value / toggle_switch)."""
    _validate_refs(netlist)
    try:
        edited = apply_edit(netlist, edit)
    except EditError as exc:
        raise ToolFailure(str(exc)) from exc
    before, after = simulate(netlist), simulate(edited)
    return CounterfactualResult(before=before, after=after, delta=delta(before, after))


@mcp.tool()
def explain_check(check_id: str) -> dict[str, Any]:
    """Static documentation for one check in the catalogue."""
    meta = checks_catalogue().get(check_id)
    if meta is None:
        raise ToolFailure(f"unknown check {check_id}")
    return {k: meta[k] for k in ("id", "name", "type", "severity", "skill", "template")}


@mcp.resource("circuit://checks")
def checks_resource() -> dict[str, Any]:
    """The constraint-check catalogue."""
    return {"checks": list(checks_catalogue().values())}


@mcp.resource("circuit://skills")
def skills_resource() -> dict[str, Any]:
    """The mastery skills taxonomy."""
    return {"skills": skills()}


@mcp.prompt()
def diagnose_netlist(netlist_json: str) -> str:
    """Ask an agent to diagnose a circuit using only checker-produced violations."""
    return (
        "Call the `check_circuit` tool on the netlist below. Explain ONLY the violations it "
        "returns, using only the numbers in each violation's evidence. If it returns no "
        "violations, say the simulator found no problems. Do not add issues of your own.\n\n"
        f"NETLIST:\n{netlist_json}"
    )


if __name__ == "__main__":
    mcp.run()
