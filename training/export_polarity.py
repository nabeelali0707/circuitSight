"""Export the learned polarity predictor (B3, ADR-0015) to ONNX and check it against PyTorch.

    uv run python -m training.export_polarity

Writes `models/polarity_cnn.onnx` and `.json` (classes, input size, sha256). Input float32
[N, 3, 64, 64], normalised like `second_look_train.to_tensor`; output logits (left, right).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from training.second_look_train import SmallNet

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    src = ROOT / "data" / "polarity" / "model.pt"
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    assert list(ckpt["classes"]) == ["left", "right"]
    net = SmallNet(2)
    net.load_state_dict(ckpt["state"])
    net.eval()
    out = ROOT / "models" / "polarity_cnn.onnx"
    torch.onnx.export(
        net,
        torch.zeros(1, 3, 64, 64),
        str(out),
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = torch.randn(8, 3, 64, 64)
    with torch.no_grad():
        ref = net(x).numpy()
    err = float(np.abs(ref - sess.run(None, {"x": x.numpy()})[0]).max())
    assert err < 1e-3, f"ONNX differs from PyTorch by {err}"
    meta = {
        "classes": ["left", "right"],
        "size": 64,
        "pad": 0.2,
        "max_abs_err": err,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{out} {out.stat().st_size / 1e6:.2f} MB, max abs error vs PyTorch {err:.2e}")


if __name__ == "__main__":
    main()
