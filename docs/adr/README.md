# Architecture Decision Records

Format: Context → Decision → Consequences → Status. Create new ones with `/new-adr`. Number them sequentially, and never edit an accepted ADR. Supersede it with a new one instead.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-dc-circuits-only-v1.md) | v1 scope: DC circuits only, no free-body diagrams | Accepted |
| [0002](0002-learned-detector-yolo26n.md) | Learned CPU detector (YOLO26n, ONNX) instead of classical CV or VLM-only detection | Accepted |
| [0003](0003-ngspice-cli-over-pyspice.md) | ngspice CLI batch mode + MNA fallback, not PySpice | Accepted |
| [0004](0004-abstain-and-hitl-over-guessing.md) | Abstain and ask (human-in-the-loop) instead of guessing | Accepted |
| [0005](0005-mcp-as-external-interface.md) | MCP as the external interface; direct calls in process | Accepted |
| [0006](0006-truth-contract-validator.md) | The LLM verbalizer is gated by a deterministic validator | Accepted |
| [0007](0007-mcp-servers-package-name.md) | MCP servers live in `mcp_servers/` (the SDK owns the `mcp` name) | Proposed |
| [0008](0008-geometry-only-polarity-mode.md) | Geometry-only polarity acceptance when no VLM is configured | Proposed |
| [0009](0009-tutor-as-state-machine.md) | The tutor loop is a plain state machine, not a second LangGraph graph | Proposed |
| [0010](0010-colab-gpu-training.md) | Detector training may run on a free Colab T4 GPU; inference stays CPU/ONNX | Proposed |
| [0011](0011-optocoupler-leds-are-other.md) | LEDs drawn inside an optocoupler or IC are labelled `other` | Accepted |
| [0012](0012-synthetic-circled-led-diode-copies.md) | Synthetic circled LED/diode copies in the training split | Tried, not adopted |
| [0013](0013-g1-fallback-hybrid-second-look.md) | Gate G1 failed on LED: hybrid path with a second look at look-alike symbols | Accepted |
| [0014](0014-led-recall-recipe-and-wider-val.md) | LED recall recipe: wider val split, LED images repeated, light class weighting | Accepted |
| [0015](0015-learned-polarity-vote.md) | Learned polarity vote from CGHD rotation labels | Accepted |
| [0016](0016-ask-for-values-without-a-reader.md) | Ask for component values when they cannot be read | Accepted |
| [0017](0017-single-machine-sqlite-deploy.md) | First deployment on one machine with SQLite | Accepted |
