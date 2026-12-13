# 08 — MCP Servers

> **Implementation note:** servers live in `mcp_servers/` and use `MCPServer` from `mcp` 2.x (the renamed `FastMCP`); see [ADR-0007](adr/0007-mcp-servers-package-name.md). Run with `uv run python -m mcp_servers.circuit_sim.server`.

Two custom servers, built with the official Python MCP SDK (`from mcp.server.fastmcp import FastMCP`; verify the current import path when installing). Both support the **stdio** transport (for Claude Desktop / Claude Code / local agents) and optionally **streamable HTTP** (for remote clients).

Tool names and schemas below are this project's design. Keep them stable once the demo ships.

## 1. `circuit-sim-mcp` ("circuit truth as a tool")
**Purpose:** let any agent check a circuit given as a netlist. It never sees images, which keeps it deterministic and cheap.

| Tool | Input | Output | Notes |
|---|---|---|---|
| `simulate_netlist` | `{netlist: Netlist, engine?: "ngspice"\|"mna"}` | `SimResult` | DC operating point |
| `check_circuit` | `{netlist, claims?: Claim[], level?: str}` | `{violations: Violation[], sim: SimResult}` | Full check catalogue |
| `counterfactual` | `{netlist, edit: {op: "flip"\|"remove"\|"set_value", component: str, value?: float}}` | `{before: SimResult, after: SimResult, delta: {...}}` | Powers "what if" sliders and the C04 evidence |
| `explain_check` | `{check_id}` | `{name, description, skill, template}` | Static docs |

**Resources:**
- `circuit://checks` (the catalogue as JSON)
- `circuit://skills` (the skills taxonomy)

**Prompt (optional):** `diagnose_netlist`, a canned prompt telling an external agent to call `check_circuit` and explain the results *only* through returned violations. This exports the truth contract to third parties.

```python
# mcp/circuit_sim/server.py (skeleton)
from mcp.server.fastmcp import FastMCP
from app.sim import simulate, run_checks, apply_edit
from app.schemas import Netlist, Claim

mcp = FastMCP("circuit-sim")

@mcp.tool()
def check_circuit(netlist: Netlist, claims: list[Claim] | None = None) -> dict:
    """Simulate a DC circuit netlist and return rule violations with evidence."""
    sim = simulate(netlist)
    return {"sim": sim.model_dump(), "violations": [v.model_dump() for v in run_checks(netlist, sim, claims or [])]}

if __name__ == "__main__":
    mcp.run()  # stdio
```

## 2. `mastery-log-mcp` ("the integration point for schools")
**Purpose:** record and query learning events. The backend is SQLite/Postgres in v1. A future adapter can write to Google Sheets or Google Classroom without changing the tool contract.

| Tool | Input | Output | Side effect |
|---|---|---|---|
| `record_attempt` | `{student_id, submission_id, skills: [{skill, outcome: "correct"\|"incorrect"\|"partial"}], violations: [check_id]}` | `{mastery: {skill: p}}` | Append-only insert + BKT update |
| `get_student_mastery` | `{student_id}` | `{skills: {skill: {p, n_attempts, last_seen}}}` | Read |
| `get_class_summary` | `{class_id, since?: date}` | `{top_violations: [...], skill_heatmap: {...}, n_students}` | Read (aggregated, no per-student PII) |
| `export_csv` | `{class_id, since?}` | `{uri}` | Writes a CSV for teachers |

**Access rules:** tools take a `class_id` / `student_id` that must match the API key's scope (simple scope check in v1). There is no delete tool over MCP; deletions go through the admin API only.

## 3. Optional third-party connections (demo extras, not core)
- **Google Sheets / Classroom export:** implement `export_csv` → upload via an existing Google MCP connector, or the Sheets API with a service account. Keep this **out of the critical path**. OAuth setup can eat a day.
- **Notion:** a weekly class misconception report page. Nice for the demo, but optional.

## 4. Using the MCP servers from Claude Desktop / Claude Code (demo of "agentic reach")
Example `claude_desktop_config.json` / `.mcp.json` entry:
```json
{
  "mcpServers": {
    "circuit-sim": { "command": "uv", "args": ["run", "--no-sync", "python", "-m", "mcp_servers.circuit_sim.server"] },
    "mastery-log": { "command": "uv", "args": ["run", "--no-sync", "python", "-m", "mcp_servers.mastery_log.server"],
                     "env": { "DATABASE_URL": "sqlite:///data/dev.db" } }
  }
}
```
Demo line: a teacher asks Claude "Which misconception is most common in class 10B this week, and give me a 3-question warm-up on it." Claude calls `get_class_summary`, then `check_circuit` on candidate warm-up circuits to **verify** each question's answer before presenting it.

## 5. Tests
- Contract tests for each tool: schema round-trip, error cases (invalid netlist → structured error, not a crash).
- The in-process MCP client test (`mcp` SDK client session over stdio) runs in CI.
