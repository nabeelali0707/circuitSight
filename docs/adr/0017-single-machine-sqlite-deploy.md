# ADR-0017: first deployment on one machine with SQLite

**Status:** Accepted (2026-12-12). Deviates from docs/03 §7, which plans Postgres and bucket storage for the pilot.

**Context:** The target is a live link by 2026-12-16 for a demo and a small pilot. The API already stores its database, LangGraph checkpoints and photos as local files, and the rate limit lives in memory.

**Decision:** Run one container with one persistent volume. The retention purge (30 days) and the erase endpoint act on that volume. The container starts as root only to take ownership of the mounted volume, then runs as an unprivileged user.

**Consequences:** Nothing new to operate, and all student data is in one place that can be wiped. No second machine is possible, a deploy causes a short interruption, and losing the volume loses the data. Move to Postgres and a bucket before a second machine is needed.

**Alternatives:** Supabase now (more accounts, secrets and code paths to test within four days); a serverless host (no disk, no ngspice process, slow cold start with the ONNX models).
