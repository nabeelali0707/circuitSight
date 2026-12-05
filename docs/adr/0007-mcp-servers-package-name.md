# ADR-0007: MCP server package is `mcp_servers/`, not `mcp/`

**Status:** Proposed

**Context:** `CLAUDE.md` and docs/13 place the MCP servers in a top-level `mcp/` package and run them with `python -m mcp.circuit_sim.server`. The official MCP Python SDK is itself the importable package `mcp` (`from mcp.server.fastmcp import FastMCP`). With the repo root on `sys.path`, a local `mcp/` package shadows the SDK, so the server module could not import `FastMCP` at all.

**Decision:** Put the servers in `mcp_servers/circuit_sim/server.py` and `mcp_servers/mastery_log/server.py`. Run them with `uv run python -m mcp_servers.circuit_sim.server`. Tool names, schemas and server names (`circuit-sim`, `mastery-log`) are unchanged.

**Consequences:**
- (+) The SDK imports cleanly; no `sys.path` tricks.
- (−) Commands in `CLAUDE.md`, docs/08 and docs/13 that say `mcp.circuit_sim` must use `mcp_servers.circuit_sim` instead.

**Note (SDK version):** the installed SDK is `mcp` 2.x, where `FastMCP` was renamed `MCPServer` (`from mcp.server import MCPServer`). The servers use the 2.x name; docs/08's `FastMCP` skeleton refers to the 1.x API.

**Alternatives considered:** keeping `mcp/` and renaming the SDK import via `importlib` (fragile); moving servers under `apps/api/app/mcp_servers` (hides the "external interface" status from ADR-0005).
