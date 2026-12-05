"""Runner, alignment, oracle HITL and the frozen-preregistration guard (docs/11)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.schemas import Ambiguity
from app.sim.builder import build

import eval.run as runner
from eval.align import align_by_label, align_netlists, graph_distance, map_pairs
from eval.datasets.generate import generate
from tests.unit.test_graph import StubPerceiver, _photo, led_circuit


@pytest.fixture(autouse=True)
def _mna(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NGSPICE_BIN", "no-ngspice-here")


def led_gold():
    return build(
        [
            ("V1", "battery", 9, "N1", "N0"),
            ("R1", "resistor", 470, "N1", "N2"),
            ("D1", "led", None, "N2", "N0"),
        ],
        ground="N0",
    )


def test_alignment_ignores_names_but_respects_roles() -> None:
    renamed = build(
        [
            ("V7", "battery", 9, "A", "B"),
            ("R9", "resistor", 470, "A", "C"),
            ("D4", "led", None, "C", "B"),
        ],
        ground="B",
    )
    assert align_netlists(renamed, led_gold()) == {"V7": "V1", "R9": "R1", "D4": "D1"}
    flipped = build(
        [
            ("V1", "battery", 9, "N1", "N0"),
            ("R1", "resistor", 470, "N1", "N2"),
            ("D1", "led", None, "N0", "N2"),
        ],
        ground="N0",
    )
    assert graph_distance(renamed, led_gold()) == 0
    assert graph_distance(flipped, led_gold()) > 0
    assert map_pairs({("C04", "D4")}, {"D4": "D1"}) == {("C04", "D1")}


def test_align_by_label_backs_off_to_unique_kind() -> None:
    gold = led_gold()
    assert align_by_label({"R1", "LED1", "Q1"}, gold) == {"R1": "R1"}
    assert align_by_label({"D7"}, gold) == {"D7": "D1"}


def test_generator_and_oracle_netlist(tmp_path, monkeypatch) -> None:
    rows = generate(tmp_path / "dcs")
    assert len(rows) > 100 and (tmp_path / "dcs" / "ASSIGNMENTS.md").exists()
    planted = {r["planted"] for r in rows}
    assert {"C03", "C04", "C05", "C06", "C07", "C08", "C10", "K01", "K03", "none"} <= planted
    monkeypatch.setattr(runner, "DATASETS", tmp_path)
    monkeypatch.setattr(runner, "REPORTS", tmp_path / "reports")
    path, summary = runner.run("variants", "oracle-netlist")
    assert summary["micro_f1"] == 1.0 and summary["hallucination_rate"] == 0.0
    assert path.with_suffix(".md").exists()
    data = json.loads(path.with_suffix(".json").read_text())
    assert "config/checks.yaml" in data["versions"]


def _photo_item(root: Path) -> str:
    d = root / "dcs" / "led_ok"
    d.mkdir(parents=True)
    (d / "netlist.json").write_text(led_gold().model_dump_json())
    (d / "errors.json").write_text("[]")
    (d / "claims.json").write_text("[]")
    (d / "photo_d01_good.png").write_bytes(_photo())
    return "dcs/led_ok/photo_d01_good.png"


@pytest.mark.parametrize(
    "system,expect_pred",
    [("full", set()), ("nohitl", {("C04", "D1")}), ("abstain", None)],
)
def test_photo_systems_with_oracle(tmp_path, monkeypatch, system, expect_pred) -> None:
    item = _photo_item(tmp_path)
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "dev.txt").write_text(item + "\n")
    monkeypatch.setattr(runner, "DATASETS", tmp_path)
    monkeypatch.setattr(runner, "SPLITS", tmp_path / "splits")
    monkeypatch.setattr(runner, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    po = led_circuit(True)  # perception read the LED backwards...
    po.ambiguities = [
        Ambiguity(
            id="polarity:D1",
            kind="polarity",
            region=(0, 0, 1, 1),
            question="I couldn't tell which way D1 points.",
            options=["as_detected", "reversed"],
            impact=1.0,
            component="D1",
        )
    ]
    from app.graph import perceiver as perceiver_mod

    monkeypatch.setattr(
        perceiver_mod.PipelinePerceiver, "from_env", classmethod(lambda cls: StubPerceiver(po))
    )
    _, summary = runner.run("dev", system)
    rep = json.loads(next((tmp_path / "reports").glob("*.json")).read_text())
    pred = rep["items"][0]["pred"]
    if expect_pred is None:
        assert pred is None and summary["coverage"] == 0.0
    else:
        assert {tuple(p) for p in pred} == expect_pred  # the oracle answers "reversed"
        assert rep["items"][0]["questions"] == 1


def test_test_split_refused_until_frozen(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "PREREG", tmp_path / "preregistration.md")
    with pytest.raises(SystemExit, match="not FROZEN"):
        runner.run("test", "oracle-netlist")
    (tmp_path / "preregistration.md").write_text("**Status:** DRAFT\n")
    with pytest.raises(SystemExit, match="not FROZEN"):
        runner.run("test", "oracle-netlist")


class _VLM:
    name, model = "fake-vlm", "fake-vlm-1"

    def __init__(self, reply):
        self.reply = reply

    def complete_json(self, prompt, schema, images=None):
        assert images and images[0]  # the photo is sent
        return json.dumps(self.reply)


def _use_vlm(monkeypatch, reply):
    import app.llm.client as client_mod
    from app.llm.client import LLMClient

    monkeypatch.setattr(
        client_mod, "get_client", lambda tier="strong": LLMClient(_VLM(reply), use_cache=False)
    )


def _b1_setup(tmp_path, monkeypatch):
    item = _photo_item(tmp_path)
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "dev.txt").write_text(item + "\n")
    monkeypatch.setattr(runner, "DATASETS", tmp_path)
    monkeypatch.setattr(runner, "SPLITS", tmp_path / "splits")
    monkeypatch.setattr(runner, "REPORTS", tmp_path / "reports")


def test_b1_transcription_runs_our_checks(tmp_path, monkeypatch) -> None:
    _b1_setup(tmp_path, monkeypatch)
    _use_vlm(
        monkeypatch,
        {
            "components": [
                {"id": "V1", "kind": "battery", "value": "9V", "nets": ["N1", "N0"]},
                {"id": "R1", "kind": "resistor", "value": "470", "nets": ["N1", "N2"]},
                {
                    "id": "D1",
                    "kind": "led",
                    "value": "",
                    "nets": ["N0", "N2"],
                },  # VLM misread polarity
                {"id": "G1", "kind": "ground", "value": "", "nets": ["N0"]},
            ]
        },
    )
    _, summary = runner.run("dev", "b1")
    rep = json.loads(next((tmp_path / "reports").glob("*.json")).read_text())
    assert [tuple(p) for p in rep["items"][0]["pred"]] == [("C04", "D1")]
    assert summary["hallucination_rate"] == 1.0  # gold is a correct circuit


def test_b1_invalid_transcription_is_no_output(tmp_path, monkeypatch) -> None:
    _b1_setup(tmp_path, monkeypatch)
    _use_vlm(
        monkeypatch,
        {
            "components": [
                {"id": "D1", "kind": "led", "value": "", "nets": ["N1"]},  # wrong arity
            ]
        },
    )
    _, summary = runner.run("dev", "b1")
    assert summary["coverage"] == 0.0


def test_ablation_c_drops_simulation_checks(tmp_path, monkeypatch) -> None:
    item = _photo_item(tmp_path)
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "dev.txt").write_text(item + "\n")
    monkeypatch.setattr(runner, "DATASETS", tmp_path)
    monkeypatch.setattr(runner, "SPLITS", tmp_path / "splits")
    monkeypatch.setattr(runner, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    from app.graph import perceiver as perceiver_mod

    monkeypatch.setattr(
        perceiver_mod.PipelinePerceiver,
        "from_env",
        classmethod(lambda cls: StubPerceiver(led_circuit(True))),
    )
    runner.run("dev", "nohitl")  # with simulation: the reversed LED is found
    runner.run("dev", "nohitl", ablation="c")  # structural only: C04 needs the simulator
    reports = sorted((tmp_path / "reports").glob("*.json"))
    by_abl = {json.loads(p.read_text())["ablation"]: json.loads(p.read_text()) for p in reports}
    assert [tuple(x) for x in by_abl[None]["items"][0]["pred"]] == [("C04", "D1")]
    assert by_abl["c"]["items"][0]["pred"] == []
    assert any("+abl-c" in p.name for p in reports)


def test_ablation_patches_are_scoped() -> None:
    from app.config import thresholds
    from app.graph.perceiver import PipelinePerceiver
    from app.perception import wires

    from eval.ablations import ablation

    before = PipelinePerceiver.from_env
    with ablation("e"):
        assert wires.thresholds()["wires"]["gap_px"] == 0
        assert thresholds()["wires"]["gap_px"] > 0  # the real config is untouched
    assert wires.thresholds()["wires"]["gap_px"] > 0
    with ablation("b"):
        assert PipelinePerceiver.from_env().mirror_vote is False
    with ablation("a"):
        assert PipelinePerceiver.from_env().voter is None
    assert PipelinePerceiver.from_env == before
