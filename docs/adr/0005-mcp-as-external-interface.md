# ADR-0005: MCP is the external interface; in-process calls on the hot path

**Status:** Accepted

**Context:** The brief requires agentic orchestration with MCP. Routing every internal call through MCP adds latency and failure modes without benefit.

**Decision:**
- The simulator/checks and the mastery log are exposed as MCP servers (`circuit-sim-mcp`, `mastery-log-mcp`) for external agents (Claude Desktop, teacher agents, a future LMS).
- The LangGraph graph calls the same Python functions directly. The exception is `update_mastery`, which goes through the MCP client, so the school-integration path is exercised in every run.

**Consequences:**
- (+) Fast hot path; MCP still central to the product story ("circuit truth as a tool").
- (+) Swapping the mastery backend (Sheets/Classroom) is a server change only.
- (−) Two code paths for sim access. Mitigation: MCP tools are thin wrappers covered by contract tests.
