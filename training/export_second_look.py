"""Export the second-look crop classifier (ADR-0013) to ONNX and check it against PyTorch.

    uv run python training/export_second_look.py --family led_diode_none

Writes `models/second_look_<family>.onnx` and `.json` (class order, crop size, padding, sha256 of
the weights). Input: float32 [N, 3, 96, 96], already normalised like `second_look_train.to_tensor`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from training.second_look_train import SmallNet

ROOT = Path(__file__).resolve().parent.parent
CLASSES = {"led_diode": ["diode", "led"], "led_diode_none": ["diode", "led", "none"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="led_diode_none", choices=sorted(CLASSES))
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--pad", type=float, default=0.25)
    a = ap.parse_args()
    src = ROOT / "data" / f"second_look_{a.family}" / "model.pt"
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    classes = list(ckpt["classes"])
    assert classes == CLASSES[a.family], f"unexpected class order {classes}"
    net = SmallNet(len(classes))
    net.load_state_dict(ckpt["state"])
    net.eval()
    out = ROOT / "models" / f"second_look_{a.family}.onnx"
    dummy = torch.zeros(1, 3, a.size, a.size)
    torch.onnx.export(
        net,
        dummy,
        str(out),
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = torch.randn(8, 3, a.size, a.size)
    with torch.no_grad():
        ref = net(x).numpy()
    got = sess.run(None, {"x": x.numpy()})[0]
    err = float(np.abs(ref - got).max())
    assert err < 1e-3, f"ONNX differs from PyTorch by {err}"
    meta = {
        "classes": classes,
        "size": a.size,
        "pad": a.pad,
        "max_abs_err": err,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{out} {out.stat().st_size / 1e6:.2f} MB, max abs error vs PyTorch {err:.2e}")


if __name__ == "__main__":
    main()
