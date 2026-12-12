"""Calibrate quality.blur_min_laplacian_var: how does the pipeline fail as a photo gets blurrier?

Every dev photo is blurred by Gaussian sigma (in pixels of the 1600 px working image), then run
through the full pipeline with no quality gate. "silent" = a wrong netlist with no question asked,
the one outcome the gate must prevent.

    uv run python -m eval.blur_gate_probe
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps" / "api"))

from app.graph.perceiver import PipelinePerceiver  # noqa: E402
from app.perception.preprocess import preprocess  # noqa: E402

from eval.real_dev import DEV_DIR, ROOT, run_photo  # noqa: E402
from training.convert_cghd import (  # noqa: E402
    CLASS_MAP,
    collect,
    load_class_map,
    load_contained_remaps,
)

SIGMAS = (0.0, 1.0, 2.0, 3.0, 4.0)
OUT = ROOT / "docs" / "research" / "blur-gate.json"


def main() -> None:
    _, cmap = load_class_map(CLASS_MAP)
    rules = load_contained_remaps(CLASS_MAP)
    items = {it.key: it for it in collect(ROOT / "data" / "raw" / "cghd")[0]}
    anns = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(DEV_DIR.glob("*.json"))]
    perceiver = PipelinePerceiver()
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for ann in anns:
            item = items[ann["photo"]]
            img = cv2.imread(str(item.image))  # applies the EXIF orientation
            for sigma in SIGMAS:
                path = Path(item.image)
                if sigma:
                    s = sigma * max(1.0, max(img.shape[:2]) / 1600)
                    path = Path(tmp) / f"{ann['photo']}_{sigma}.jpg"
                    cv2.imwrite(str(path), cv2.GaussianBlur(img, (0, 0), s))
                metric = preprocess(path.read_bytes()).quality["blur"]
                r = run_photo(
                    ann, dataclasses.replace(item, image=path), "full", perceiver, cmap, rules
                )
                rows.append(
                    {
                        "photo": ann["photo"],
                        "sigma": sigma,
                        "blur": round(metric, 2),
                        "status": r["status"],
                        "relaxed": r["relaxed"],
                        "asked": r["asked"],
                        "silent": int(r["status"] == "ok" and not r["asked"] and not r["relaxed"]),
                    }
                )
    OUT.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for sigma in SIGMAS:
        rs = [r for r in rows if r["sigma"] == sigma]
        b = sorted(r["blur"] for r in rs)
        print(
            f"sigma {sigma}: blur min/median/max {b[0]}/{b[len(b) // 2]}/{b[-1]} | "
            f"right {sum(r['relaxed'] for r in rs)}/{len(rs)} "
            f"retake {sum(r['status'] != 'ok' for r in rs)} silent {sum(r['silent'] for r in rs)}"
        )
    print("silent cases:", [(r["photo"], r["sigma"], r["blur"]) for r in rows if r["silent"]])


if __name__ == "__main__":
    main()
