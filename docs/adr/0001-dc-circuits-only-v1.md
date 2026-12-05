# ADR-0001: v1 scope is DC circuits only (no free-body diagrams)

**Status:** Accepted

**Context:** The original project idea covered circuits *and* free-body diagrams (FBDs). The Sketch2Feedback results reported in the research show opposite architecture winners: the grammar pipeline beat end-to-end on circuits (0.329 vs 0.038 micro-F1), while end-to-end beat grammar on FBDs (0.471 vs 0.263). Supporting both in 30 days would mean two perception designs.

**Decision:** v1 supports DC schematic circuits only (R, sources/batteries, LED/diode, switch, lamp, capacitor-as-open, ground). FBDs, AC, transistors and breadboards are out of scope.

**Consequences:**
- (+) One perception design, deeper evaluation, cleaner hypotheses.
- (−) A narrower market story. Mitigation: the roadmap shows FBDs as v2 with a different design.
- (−) Capacitors only matter as open circuits in DC. This is acceptable.
