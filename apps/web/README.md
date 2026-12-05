# CircuitSight web

Next.js (App Router) + TypeScript + Tailwind frontend. Spec: [docs/10-frontend-ux.md](../../docs/10-frontend-ux.md).

```bash
pnpm --dir apps/web install
pnpm --dir apps/web dev          # http://localhost:3000, talks to the API at NEXT_PUBLIC_API_URL (default http://localhost:8000)
pnpm --dir apps/web test         # vitest: reducer, layout, formatting, photo check
pnpm --dir apps/web lint && pnpm --dir apps/web typecheck && pnpm --dir apps/web build
```

Until the detector is trained, `uv run python scripts/dev_stub_api.py` serves the API with a canned
perceiver (reversed LED + one polarity question) so every screen can be exercised.

Routes: `/` (pseudonymous session), `/s/[token]` (capture + claims), `/s/[token]/sub/[sid]`
(live analysis, confirmation sheet, feedback, tutor, what-if). Strings live in `src/messages/en.json`.
