"""training/train.py: argument building, data.yaml resolution and the Gate G1 report.

Ultralytics is not installed in the default environment; these cover the pure helpers only.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from training import train


def test_build_train_args_settings() -> None:
    args = train.build_train_args(Path("d.yaml"), device="cuda", project=Path("/drive/runs"))
    assert args["device"] == "0"
    assert args["imgsz"] == 640
    assert 60 <= args["epochs"] <= 100
    assert args["patience"] > 0
    assert args["seed"] == train.global_seed() == 1234
    assert args["deterministic"] is True
    assert args["degrees"] == 10.0
    assert 0 < args["perspective"] <= 0.001
    assert args["fliplr"] == 0.0 and args["flipud"] == 0.0  # polarity is not mirror-invariant
    assert args["project"] == str(Path("/drive/runs"))
    assert args["exist_ok"] is True and args["save_period"] > 0
    assert "augmentations" not in args  # added in main() so this stays importable without albu


def test_build_train_args_validates_device() -> None:
    assert train.build_train_args(Path("d.yaml"), device="cpu")["device"] == "cpu"
    with pytest.raises(ValueError):
        train.build_train_args(Path("d.yaml"), device="tpu")


def test_resolve_relative_data_yaml(tmp_path: Path) -> None:
    ds = tmp_path / "cghd_yolo"
    ds.mkdir()
    cfg = ds / "data.yaml"
    cfg.write_text(yaml.safe_dump({"path": ".", "train": "images/train", "names": {0: "a"}}))
    out = train.resolve_data_yaml(cfg, out_dir=tmp_path / "run")
    assert out == tmp_path / "run" / "data.resolved.yaml"
    data = yaml.safe_load(out.read_text())
    assert Path(data["path"]) == ds.resolve()
    assert data["train"] == "images/train"
    # an absolute path is used as is, no copy
    absolute = tmp_path / "abs.yaml"
    absolute.write_text(yaml.safe_dump({"path": ds.resolve().as_posix()}))
    assert train.resolve_data_yaml(absolute) == absolute
    # --data-root overrides
    other = train.resolve_data_yaml(cfg, data_root=tmp_path / "elsewhere", out_dir=tmp_path / "r2")
    assert Path(yaml.safe_load(other.read_text())["path"]) == tmp_path / "elsewhere"


def test_gate_report_pass_and_fail() -> None:
    names = {0: "resistor", 1: "led", 2: "diode", 3: "other"}
    rec = {"resistor": 0.9, "led": 0.8, "diode": 0.76, "other": 0.1}
    ap50 = {"resistor": 0.7, "led": 0.6, "diode": 0.5, "other": 0.0}
    rep = train.gate_report(names, ap50, {k: v / 2 for k, v in ap50.items()}, rec)
    assert rep["map50_excl_other"] == pytest.approx(0.6)  # `other` excluded
    assert rep["gate_g1"] is True
    assert rep["per_class"]["led"] == {"ap50": 0.6, "ap50_95": 0.3, "recall": 0.8}
    assert set(rep["missing_report_classes"]) == {"battery", "junction", "crossover"}
    rep = train.gate_report(names, ap50, ap50, {**rec, "diode": 0.7})
    assert rep["gate_g1"] is False  # diode recall below 0.75
    rep = train.gate_report(names, {k: 0.5 for k in ap50}, ap50, rec)
    assert rep["gate_g1"] is False  # mAP below 0.60
    no_led = {k: v for k, v in ap50.items() if k != "led"}
    rep = train.gate_report(names, no_led, no_led, {k: v for k, v in rec.items() if k != "led"})
    assert rep["gate_g1"] is False and rep["recall"]["led"] is None  # no evidence is not a pass


def test_metrics_summary_from_ultralytics_shape() -> None:
    box = SimpleNamespace(
        map50=0.71,
        map=0.42,
        ap_class_index=[0, 1],
        ap50=[0.8, 0.62],
        ap=[0.5, 0.3],
        r=[0.9, 0.8],
    )
    s = train.metrics_summary(SimpleNamespace(box=box, names={0: "resistor", 1: "led"}))
    assert s["map50"] == 0.71 and s["map50_95"] == 0.42
    assert s["per_class"]["led"]["recall"] == 0.8
    assert s["gate_g1"] is False  # diode missing


def test_resume_without_checkpoint_fails_cleanly(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=object))
    rc = train.main(["--resume", "--project", str(tmp_path), "--name", "x"])
    assert rc == 2


def test_cls_pw_is_off_by_default_and_validated() -> None:
    assert "cls_pw" not in train.build_train_args(Path("d.yaml"), device="cuda")
    assert train.build_train_args(Path("d.yaml"), device="cuda", cls_pw=0.25)["cls_pw"] == 0.25
    with pytest.raises(ValueError, match="cls_pw"):
        train.build_train_args(Path("d.yaml"), device="cuda", cls_pw=1.5)
