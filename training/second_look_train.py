"""Train the second-look crop classifier (ADR-0013) on CPU. Train split only; val is the dev measure.

    uv run python training/second_look_train.py --family led_diode --epochs 30

Writes `<data dir>/model.pt` and `<data dir>/val_probs.npz`. The test split is never read.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


class SmallNet(nn.Module):
    """About 0.2 M parameters: four conv blocks, global average pool, linear head."""

    def __init__(self, n_classes: int) -> None:
        super().__init__()
        ch = [3, 24, 48, 96, 128]
        blocks: list[nn.Module] = []
        for a, b in zip(ch[:-1], ch[1:], strict=True):
            blocks += [
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1], n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=(2, 3)))


def to_tensor(x: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
    return (t - 0.5) / 0.25


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Flips, 90-degree turns, small affine, brightness/contrast. Arrows survive all of these."""
    b = x.shape[0]
    k = int(torch.randint(0, 4, (1,), generator=g))
    x = torch.rot90(x, k, dims=(2, 3))
    flip = torch.rand(b, generator=g) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    ang = (torch.rand(b, generator=g) - 0.5) * 2 * 0.35  # +-20 degrees
    sc = 1 + (torch.rand(b, generator=g) - 0.5) * 0.3
    tr = (torch.rand(b, 2, generator=g) - 0.5) * 0.16
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack(
        [torch.stack([cos, -sin, tr[:, 0]], 1), torch.stack([sin, cos, tr[:, 1]], 1)], 1
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    gain = 1 + (torch.rand(b, 1, 1, 1, generator=g) - 0.5) * 0.6
    bias = (torch.rand(b, 1, 1, 1, generator=g) - 0.5) * 0.8
    return x * gain + bias


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", default="led_diode")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    d = a.data or ROOT / "data" / f"second_look_{a.family}"
    torch.manual_seed(1234)
    np.random.seed(1234)
    g = torch.Generator().manual_seed(1234)
    tr, va = np.load(d / "train.npz"), np.load(d / "val.npz")
    classes = sorted(set(tr["y"].tolist()))
    ytr = torch.tensor([classes.index(c) for c in tr["y"]])
    yva = torch.tensor([classes.index(c) for c in va["y"]])
    xtr, xva = to_tensor(tr["x"]), to_tensor(va["x"])
    counts = torch.bincount(ytr, minlength=len(classes)).float()
    w = (counts.sum() / counts / len(classes)) ** 0.5  # soft class weighting
    model = SmallNet(len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    steps = a.epochs * ((len(xtr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    print(
        f"classes {classes}  train {len(xtr)}  val {len(xva)}  params {sum(p.numel() for p in model.parameters()):,}"
    )
    t0 = time.time()
    best = (-1.0, 0)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), a.batch):
            idx = perm[i : i + a.batch]
            loss = F.cross_entropy(
                model(augment(xtr[idx], g)), ytr[idx], weight=w, label_smoothing=0.05
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(xva[i : i + 256]) for i in range(0, len(xva), 256)])
        pred = logits.argmax(1)
        recalls = [float((pred[yva == c] == c).float().mean()) for c in range(len(classes))]
        bal = sum(recalls) / len(recalls)
        print(
            f"ep {ep + 1:2d}  loss {loss.item():.3f}  val recall "
            + "  ".join(f"{c} {r:.3f}" for c, r in zip(classes, recalls, strict=True))
            + f"  [{time.time() - t0:.0f}s]",
            flush=True,
        )
        if bal > best[0]:
            best = (bal, ep + 1)
    # Keep the LAST epoch (no picking the best epoch on val: that would tune on the dev set).
    torch.save({"state": model.state_dict(), "classes": classes}, d / "model.pt")
    with torch.no_grad():
        probs = torch.softmax(
            torch.cat([model(xva[i : i + 256]) for i in range(0, len(xva), 256)]), 1
        ).numpy()
    np.savez(
        d / "val_probs.npz",
        probs=probs,
        y=np.array(va["y"]),
        key=np.array(va["key"]),
        box=va["box"],
    )
    print(
        f"done in {time.time() - t0:.0f}s; saved last epoch (best balanced recall was epoch {best[1]}, not used)"
    )


if __name__ == "__main__":
    main()
