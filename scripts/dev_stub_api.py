"""Dev only: run the API with a canned perceiver so the frontend can be exercised end to end
before the detector is trained. Never used in production or in the eval.

    uv run python scripts/dev_stub_api.py          # API on :8000, any photo -> the circuit below

The canned circuit (coordinates fit a 1200x900 photo): V1 9 V on the left, R1 470 Ω on top,
D1 an LED on the right drawn reversed, with one polarity question for D1 so the confirmation
sheet shows. Answer "as_detected" to keep the mistake, "reversed" to fix it.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "apps" / "api"), str(ROOT)]

import uvicorn  # noqa: E402
from app.api.service import Service  # noqa: E402
from app.graph.perceiver import PerceptionOutput  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas import Ambiguity, make_two_terminal  # noqa: E402


class CannedPerceiver:
    def perceive(self, pp):  # noqa: ANN001, ANN201
        v1 = make_two_terminal("V1", "battery", 9.0, bbox=(170, 410, 230, 490), det_conf=0.93)
        r1 = make_two_terminal("R1", "resistor", 470.0, bbox=(550, 175, 650, 225), det_conf=0.91)
        r1.value_text = "470R"
        d1 = make_two_terminal("D1", "led", bbox=(970, 410, 1030, 490), det_conf=0.88)
        d1.polarity, d1.polarity_conf = "unknown", 0.55
        for c, pts in (
            (v1, [(200, 410), (200, 490)]),
            (r1, [(550, 200), (650, 200)]),
            (d1, [(1000, 490), (1000, 410)]),  # anode at the bottom: points the wrong way
        ):
            for t, p in zip(c.terminals, pts, strict=True):
                t.xy = p
        groups = [{"V1.pos", "R1.a"}, {"R1.b", "D1.cathode"}, {"D1.anode", "V1.neg"}]
        amb = Ambiguity(
            id="polarity:D1",
            kind="polarity",
            region=d1.bbox,
            question="I couldn't tell which way D1 points. Is the bar (cathode) where I marked it?",
            options=["as_detected", "reversed"],
            impact=1.0,
            component="D1",
            terminals=["D1.anode", "D1.cathode"],
        )
        return PerceptionOutput([v1, r1, d1], groups, [amb], versions={"perceiver": "dev-stub"})


if __name__ == "__main__":
    data = ROOT / "data" / "dev_stub"
    data.mkdir(parents=True, exist_ok=True)
    service = Service(
        perceiver=CannedPerceiver(),
        checkpoint_path=str(data / "cp.sqlite"),
        db_url=f"sqlite:///{(data / 'db.sqlite').as_posix()}",
    )
    uvicorn.run(create_app(service=service), port=8000)
