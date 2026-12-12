"""Roadmap C1: run the real LLM over the golden circuits and count what the validator lets through.

    uv run python scripts/llm_check.py        # needs one API key in .env; makes about 40 calls

Only built-in circuits are sent, never a photo or student text. A rejected answer is not a failure
of the app (the student then sees the fixed wording), but the share of rejections should be small.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "apps" / "api"), str(ROOT)]

from app.llm.client import get_client  # noqa: E402
from app.llm.tutor import generate_hint  # noqa: E402
from app.llm.verbalizer import verbalize  # noqa: E402
from app.sim import run_checks, simulate  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from tests.sim.golden_decks import GOLDEN, deck  # noqa: E402


def main() -> int:
    load_dotenv(ROOT / ".env")
    client = get_client("strong")
    if client is None:
        print("No API key found. Put GOOGLE_API_KEY or ANTHROPIC_API_KEY into .env first.")
        return 1
    print(f"model: {client.version}\n")
    texts = hints = ok_texts = ok_hints = 0
    for name in sorted(GOLDEN):
        nl = deck(name)
        violations = run_checks(nl, simulate(nl))
        if not violations:
            continue
        bundle, report = verbalize(violations, client)
        texts += 1
        ok_texts += report["source"] == "llm"
        print(f"[{name}] {report['source']} after {report['attempts']} attempt(s)")
        for m in bundle.messages:
            print(f"   {m.violation_id}: {m.explanation}")
        for e in report["errors"]:
            print(f"   rejected: {e}")
        for level in (1, 3):
            hint, source = generate_hint(violations[0], level, [], client)
            hints += 1
            ok_hints += source == "llm"
            print(f"   hint L{level} ({source}): {hint}")
    print(
        f"\nexplanations from the LLM: {ok_texts}/{texts}; hints from the LLM: {ok_hints}/{hints}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
