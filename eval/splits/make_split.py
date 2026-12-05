"""Build the dev/test split of D-CS photos (docs/11 §2.1 step 5).

30% dev / 70% test, grouped by drawer (no drawer in both) and stratified by planted error type:
drawers are assigned greedily so each split's error-type mix tracks the target ratio. Writes
`dev.txt`, `test.txt` and `test.sha256` (sha256 of every test photo, for the freeze).

    uv run python -m eval.splits.make_split --seed 0

Run it ONCE, after all photos are in. After the first test-set run, `test.sha256` is frozen
(CLAUDE.md rule 5) and this script refuses to overwrite it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHOTO_RE = re.compile(r"^photo_(?P<drawer>[A-Za-z0-9]+)_(?P<light>good|shadow)\.(jpe?g|png|heic)$")


def collect(datasets: Path) -> list[tuple[str, str, str]]:
    """(relative photo path, drawer, planted type) for every photo under datasets/dcs."""
    out = []
    for meta in sorted((datasets / "dcs").glob("*/meta.json")):
        planted = json.loads(meta.read_text(encoding="utf-8"))["planted"]
        for photo in sorted(meta.parent.iterdir()):
            m = PHOTO_RE.match(photo.name)
            if m:
                rel = str(photo.relative_to(datasets)).replace("\\", "/")
                out.append((rel, m.group("drawer"), planted))
    return out


def split(
    photos: list[tuple[str, str, str]], dev_frac: float = 0.3, seed: int = 0
) -> tuple[list[str], list[str]]:
    by_drawer: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for p in photos:
        by_drawer[p[1]].append(p)
    drawers = sorted(by_drawer)
    random.Random(seed).shuffle(drawers)
    total = Counter(p[2] for p in photos)
    dev_counts: Counter[str] = Counter()
    dev: list[str] = []
    test: list[str] = []
    dev_n = 0
    for d in drawers:
        items = by_drawer[d]
        mix = Counter(p[2] for p in items)
        # put the drawer in dev while that keeps dev's size and per-type shares under target
        under = all(dev_counts[t] + mix[t] <= max(1.0, dev_frac * total[t]) + 0.5 for t in mix)
        if dev_n + len(items) <= dev_frac * len(photos) + 0.5 and under:
            dev += [p[0] for p in items]
            dev_counts.update(mix)
            dev_n += len(items)
        else:
            test += [p[0] for p in items]
    return sorted(dev), sorted(test)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build dev/test split files")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-frac", type=float, default=0.3)
    ap.add_argument("--datasets", default=str(ROOT / "eval" / "datasets"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "splits"))
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "test.sha256").exists():
        raise SystemExit("test.sha256 exists: the test split is frozen (CLAUDE.md rule 5)")
    datasets = Path(args.datasets)
    photos = collect(datasets)
    if not photos:
        raise SystemExit("no photos found (expected dcs/<variant>/photo_<drawer>_<light>.jpg)")
    dev, test = split(photos, args.dev_frac, args.seed)
    (out / "dev.txt").write_text("\n".join(dev) + "\n", encoding="utf-8")
    (out / "test.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
    lines = [f"{hashlib.sha256((datasets / p).read_bytes()).hexdigest()}  {p}" for p in test]
    (out / "test.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"dev {len(dev)} / test {len(test)} photos")


if __name__ == "__main__":
    main()
