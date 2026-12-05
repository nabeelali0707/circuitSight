"""Split builder: grouped by drawer, stratified, never overwrites a frozen test split."""

from __future__ import annotations

import json
import sys

import pytest

from eval.splits import make_split


def _fake(root, n_drawers=10):
    types = ["none", "C04", "C05", "C06"]
    for v, t in enumerate(types * 3):
        d = root / "dcs" / f"var{v}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"planted": t}))
        for k in range(n_drawers):
            if (v + k) % 2 == 0:
                (d / f"photo_d{k:02d}_good.jpg").write_bytes(f"{v}-{k}".encode())


def test_split_grouped_by_drawer_and_sized(tmp_path) -> None:
    _fake(tmp_path)
    photos = make_split.collect(tmp_path)
    dev, test = make_split.split(photos, 0.3, seed=0)
    assert set(dev).isdisjoint(test) and len(dev) + len(test) == len(photos)
    drawer = lambda p: p.split("photo_")[1].split("_")[0]  # noqa: E731
    assert {drawer(p) for p in dev}.isdisjoint({drawer(p) for p in test})
    assert 0.15 <= len(dev) / len(photos) <= 0.35


def test_main_refuses_to_overwrite_frozen_split(tmp_path, monkeypatch) -> None:
    _fake(tmp_path)
    out = tmp_path / "splits"
    out.mkdir()
    argv = ["make_split", "--datasets", str(tmp_path), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    make_split.main()
    n_test = len((out / "test.txt").read_text().split())
    assert (out / "test.sha256").read_text().count("\n") == n_test
    with pytest.raises(SystemExit, match="frozen"):
        make_split.main()
