# 14 — Testing Strategy

| Layer | Test type | Tooling | Gate |
|---|---|---|---|
| `sim/values.py` | Unit + table-driven ("4k7", "2M2", "470R", "9 V", "20mA") | pytest | 100% branch coverage |
| `sim/spice.py`, `sim/mna.py` | Golden decks + property tests (MNA ≡ ngspice on random linear networks; scaling laws) | pytest, hypothesis | Must pass in CI |
| `sim/checks/*` | Positive/negative per check; known-good set yields zero violations; suppression rules | pytest | Must pass |
| `perception/*` | Golden fixtures (20 images → expected netlist), stage-level metrics | pytest + `networkx.is_isomorphic` | No regression > 1 fixture vs `main` |
| `llm/verbalizer.validate` | Adversarial bundles: invented violation IDs, extra numbers, unit-converted numbers (0.0149 A vs 14.9 mA), component IDs not in evidence, solution leaks at L1 | pytest | 100% of rules covered |
| `llm/*` calls | Recorded-response tests (cassettes) via the response cache; schema validation | pytest + respx | Must pass offline |
| Graph | Routing tests with stubbed nodes: quality fail → retake; risk > max → abstain; interrupt → resume; loop guard | pytest-asyncio | Must pass |
| API | Contract tests (OpenAPI), SSE event order, upload limits, EXIF stripped | pytest + httpx | Must pass |
| MCP | Tool schema round-trip; invalid netlist → structured error; stdio client session | `mcp` client | Must pass |
| E2E | 10 real photos through the full stack with live APIs (nightly or manual) | pytest -m e2e | Monitored, not blocking |
| Frontend | Component tests for overlay rendering; Playwright smoke: upload fixture → see violations | Vitest, Playwright | Smoke must pass before deploy |

## Golden fixture format
```
tests/golden/perception/fx_007/
  image.jpg
  expected_netlist.json      # components (kind, polarity), nets as sets of terminal roles
  expected_violations.json   # check_ids + components
  notes.md                   # what makes this fixture hard (e.g. "X crossing without dot")
```
Cover the hard cases deliberately: X-crossing without a dot, a T-junction with a dot, a gap in a wire, a rotated LED, a battery drawn vertically, a component touching a ruled line, a shadowed photo, a pencil drawing, and a sketch with a crossed-out (scribbled) component.

## Regression discipline
- Every bug found in the pilot → becomes a golden fixture before the fix.
- Every prompt change → re-run the verbalizer cassette suite plus the dev benchmark; record the delta in the PR.
