"""training/export_onnx.py helpers and hygiene checks on the Colab and Kaggle notebooks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

from training import export_onnx

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "training" / "colab_train.ipynb"
KAGGLE = ROOT / "training" / "kaggle_train.ipynb"


def test_sha256_and_sample_images(tmp_path: Path) -> None:
    for name in ("b.png", "a.jpg", "c.txt", "d.JPEG"):
        (tmp_path / name).write_bytes(name.encode())
    assert [p.name for p in export_onnx.sample_images(tmp_path, 2)] == ["a.jpg", "b.png"]
    assert len(export_onnx.sample_images(tmp_path, 10)) == 3
    assert export_onnx.sha256_file(tmp_path / "a.jpg") == hashlib.sha256(b"a.jpg").hexdigest()


class _T(list):  # mimics torch tensors' .tolist()
    def tolist(self) -> list:
        return list(self)


def test_predictions_record() -> None:
    boxes = SimpleNamespace(xyxy=_T([[1.234, 2.0, 30.0, 40.0]]), conf=_T([0.912345]), cls=_T([1.0]))
    rec = export_onnx.predictions_record(
        [SimpleNamespace(path="/x/val/img1.jpg", boxes=boxes)], {0: "resistor", 1: "led"}
    )
    assert rec["images"]["img1.jpg"] == [
        {"cls": "led", "conf": 0.91234, "xyxy": [1.23, 2.0, 30.0, 40.0]}
    ]
    assert rec["conf"] == export_onnx.PRED_CONF


def test_notebook_has_no_outputs_or_secrets() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    text = NOTEBOOK.read_text(encoding="utf-8")
    for pattern in (
        r"sk-[A-Za-z0-9]{10,}",
        r"AIza[0-9A-Za-z_\-]{20,}",
        r"ghp_[A-Za-z0-9]{20,}",
        r"(?i)api[_-]?key\s*=",
        r"(?i)token\s*=",
        r"@gmail\.com",
        r"eval/datasets",
    ):
        assert not re.search(pattern, text), pattern


def test_notebook_covers_required_steps() -> None:
    src = "\n".join(
        "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    )
    for needle in (
        "drive.mount",
        "torch.cuda.is_available()",
        "ultralytics==",
        "albumentations==",
        "seeds.yaml",
        "training/train.py --cfg",
        "--resume",
        "metrics_summary",
        "training/export_onnx.py",
        "onnx_predictions.json",
    ):
        assert needle in src, needle


def test_kaggle_notebook_hygiene_and_steps() -> None:
    text = KAGGLE.read_text(encoding="utf-8")
    nb = json.loads(text)
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    for pattern in (
        r"sk-[A-Za-z0-9]{10,}",
        r"AIza[0-9A-Za-z_\-]{20,}",
        r"ghp_[A-Za-z0-9]{20,}",
        r"(?i)api[_-]?key\s*=",
        r"(?i)token\s*=",
        r"@gmail\.com",
        r"eval/datasets",
    ):
        assert not re.search(pattern, text), pattern
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    for needle in (
        "torch.cuda.is_available()",
        "ultralytics==",
        "CODE_ZIP_B64",
        "ZENODO_MD5",
        "seeds.yaml",
        "training/train.py --cfg",
        "--resume",
        "metrics_summary",
        "training/export_onnx.py",
    ):
        assert needle in src, needle
    assert "drive.mount" not in src
