# ADR-0008: Geometry-only polarity mode when no VLM is configured

**Status:** Proposed

**Context:** docs/05 §3.2 accepts a polarity only when at least 2 of 3 votes agree (geometry, VLM crop A, VLM crop B mirrored). The spec does not say what happens when no VLM provider is configured (offline dev, CI, a school that disallows third-party APIs, or an API outage). Read literally, a single geometry vote can never reach "2 of 3", so every LED, diode and battery would become a `polarity` ambiguity (impact 1.0). With `hitl_max` = 2.5, any circuit with three polarized parts would abstain outright.

**Decision:** When the VLM votes are absent (not "unsure", absent), polarity is accepted from the geometry vote alone if its confidence is at least `polarity_geometry_only_accept` (default **0.9**, stricter than `polarity_accept` = 0.8). Below that it becomes a `polarity` ambiguity, as before. When VLM votes are present, the 2-of-3 rule, the A/B mirror contradiction check and `polarity_accept` apply unchanged. DC sources and polarized capacitors always get "unsure" from geometry in v1, so without a VLM they are always confirmed by the student.

**Consequences:**
- (+) The pipeline stays usable with zero external calls; the student is asked only about symbols the geometry cannot read clearly.
- (+) Still "abstain over guess": the geometry-only bar is higher than the combined bar.
- (−) Geometry-only accuracy must be measured separately. The ablation "geometry-only vs VLM-only vs combined" in docs/11 already covers this; report the geometry-only accept rate and error rate on the dev split before relying on this mode in a classroom.

**Alternatives considered:** always asking without a VLM (too many questions, frequent abstention); lowering the bar to 0.8 (one vote with no cross-check should not get the same bar as three).
