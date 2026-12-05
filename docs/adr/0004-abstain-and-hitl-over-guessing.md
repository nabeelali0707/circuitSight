# ADR-0004: Abstain and ask instead of guessing

**Status:** Accepted

**Context:** The research reports that recognition errors on handwritten circuit work are common (EDU-CIRCUIT-HW) and that polarity is a dominant failure mode. A wrong "your LED is reversed" message, caused by a misread, damages trust and teaches the wrong thing.

**Decision:**
- Every perception output carries a confidence. Unresolved ambiguities get an `impact` score.
- If the total risk is ≤ `HITL_MAX`, the graph interrupts and asks at most 3 questions.
- If the risk stays above `RESIDUAL_MAX` after one round, the system abstains and highlights the regions.
- Perception doubts are never phrased as student errors.

**Consequences:**
- (+) Higher precision on answered cases (H4 measures this), and confirmations become labels.
- (−) Lower coverage and some friction. Mitigation: cap the questions, use visual crops, and make answers one tap.
- (−) The evaluation must report coverage and run S-noHITL to stay honest. The oracle HITL overstates real performance.
