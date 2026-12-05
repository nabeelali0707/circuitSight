# ADR-0009: The tutor loop is a plain state machine, not a second LangGraph graph

**Status:** Proposed

**Context:** docs/04 §6 sketches a `tutor_graph` (load_result → choose_target → hint_policy → generate_hint → validate_hint → wait for the student → classify_reply → route). Each student turn is one HTTP request, and between turns there is nothing to run. Every decision in that flow (target order, escalation, reveal, turn cap) is deterministic and must be unit-testable without an LLM.

**Decision:** Implement the flow as `llm/tutor.py` (`start`, `step`, `TutorState`). One call to `step` handles one student turn. The state is serialized to the `tutor_states` table after every turn, and each turn is logged in `tutor_turns`. The nodes and edges in docs/04 §6 map one-to-one onto `step`'s branches. The LLM is used only inside `generate_hint` (validated, with template fallback) and `classify_reply`.

**Consequences:**
- (+) No interrupt/resume plumbing for a loop that always waits for the student; easy to test exhaustively (`tests/unit/test_tutor.py`).
- (+) Tutor turns are queryable rows for the teacher dashboard and the H5 study.
- (−) No LangGraph checkpoint history or LangSmith graph view for the tutor; LLM calls are still traced individually.
- Redraw handling (`redraw_uploaded`) is `diff_violations` plus a new analysis run linked by `parent_submission_id`; wiring it into the API is still to do.

**Alternatives considered:** a LangGraph graph with `interrupt()` per student turn (more moving parts, same behaviour).
