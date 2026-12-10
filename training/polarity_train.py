"""Train and score the learned polarity predictor (B3, ADR-0015) on CPU.

    uv run python training/polarity_train.py --epochs 40
    uv run python training/polarity_train.py --score val      # only after training

Input: 64x64 axis-normalised RGB crop (data/polarity from `polarity_crops.py`). Output: which
side the cathode / negative terminal is on (left or right of the normalised crop). Train split
only; val is the dev measure; test is read once, at the end, with `--score test`.
Augmentation uses the symmetry of the task: a horizontal flip swaps the label, a vertical flip
keeps it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from training.second_look_train import SmallNet, to_tensor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "polarity"
CLASSES = ["led", "diode", "battery", "capacitor_polarized"]


def load(split: str) -> dict[str, np.ndarray]:
    d = np.load(DATA / f"{split}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def augment(
    x: torch.Tensor, y: torch.Tensor, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    b = x.shape[0]
    hf = torch.rand(b, generator=g) < 0.5
    x = torch.where(hf[:, None, None, None], x.flip(3), x)
    y = torch.where(hf, 1 - y, y)
    vf = torch.rand(b, generator=g) < 0.5
    x = torch.where(vf[:, None, None, None], x.flip(2), x)
    ang = (torch.rand(b, generator=g) - 0.5) * 2 * 0.15  # +-8.6 degrees
    sc = 1 + (torch.rand(b, generator=g) - 0.5) * 0.3
    tr = (torch.rand(b, 2, generator=g) - 0.5) * 0.16
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack(
        [torch.stack([cos, -sin, tr[:, 0]], 1), torch.stack([sin, cos, tr[:, 1]], 1)], 1
    )
    x = F.grid_sample(
        x,
        F.affine_grid(theta, list(x.shape), align_corners=False),
        padding_mode="border",
        align_corners=False,
    )
    gain = 1 + (torch.rand(b, 1, 1, 1, generator=g) - 0.5) * 0.6
    bias = (torch.rand(b, 1, 1, 1, generator=g) - 0.5) * 0.6
    gray = torch.rand(b, generator=g) < 0.3
    x = torch.where(gray[:, None, None, None], x.mean(1, keepdim=True).expand_as(x), x)
    return x * gain + bias, y


def train(epochs: int, seed: int) -> None:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    tr, va = load("train"), load("val")
    xt, yt = to_tensor(tr["x"]), torch.from_numpy(tr["y"].astype(np.int64))
    xv, yv = to_tensor(va["x"]), torch.from_numpy(va["y"].astype(np.int64))
    net = SmallNet(2)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    steps = epochs * ((len(xt) + 63) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), 64):
            idx = perm[i : i + 64]
            xb, yb = augment(xt[idx], yt[idx], g)
            loss = F.cross_entropy(net(xb), yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                acc = (net(xv).argmax(1) == yv).float().mean().item()
            print(
                f"epoch {ep + 1}/{epochs} loss {loss.item():.3f} val acc {acc:.3f} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
    torch.save({"state": net.state_dict(), "classes": ["left", "right"]}, DATA / "model.pt")


def probs(split: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    d = load(split)
    net = SmallNet(2)
    net.load_state_dict(
        torch.load(DATA / "model.pt", map_location="cpu", weights_only=False)["state"]
    )
    net.eval()
    x = to_tensor(d["x"])
    with torch.no_grad():
        # test-time symmetry: average with the flipped crop (flip swaps the label)
        p = F.softmax(net(x), 1) + F.softmax(net(x.flip(3)), 1).flip(1)
    return d, (p / 2).numpy()


def score(split: str) -> None:
    d, p = probs(split)
    y, cls = d["y"], d["cls"]
    pred, conf = p.argmax(1), p.max(1)
    geo, gconf = d["geo_side"], d["geo_conf"]
    print(f"== {split}: {len(y)} symbols, drafters {sorted(set(d['drafter'].tolist()))}")
    print("axis picked correctly by the current tracer:", f"{d['axis_ok'].mean():.3f}")

    def line(name: str, ans: np.ndarray, right: np.ndarray, n: int) -> str:
        a = int(ans.sum())
        w = int((ans & ~right).sum())
        return (
            f"  {name:<34} answered {a / n:5.2f} | wrong {w / n:5.3f} ({w}/{n}) | "
            f"asked {(n - a) / n:5.2f} | acc when answered {1 - w / max(a, 1):.3f}"
        )

    for sel_name, sel in [("all", np.ones(len(y), bool))] + [(c, cls == c) for c in CLASSES]:
        n = int(sel.sum())
        if n == 0:
            continue
        print(f"[{sel_name}] n={n}")
        g_ans = (geo[sel] != -1) & (gconf[sel] >= 0.9)
        print(line("geometry (accept 0.9)", g_ans, geo[sel] == y[sel], n))
        for tau in (0.6, 0.8, 0.9, 0.95, 0.99):
            ans = conf[sel] >= tau
            print(line(f"learned (conf >= {tau})", ans, pred[sel] == y[sel], n))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--score", choices=["val", "test"])
    a = ap.parse_args()
    if a.score:
        score(a.score)
    else:
        train(a.epochs, a.seed)
