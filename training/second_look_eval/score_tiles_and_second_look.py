import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, "apps/api")
sys.path.insert(0, ".")
from app.perception.detect import Detector, _letterbox, decode

from training.second_look_crops import square_crop
from training.second_look_train import SmallNet, to_tensor

root = Path("data/cghd_yolo")
det = Detector.load()
classes = det.classes
ck = torch.load("data/second_look_led_diode_none/model.pt")
net = SmallNet(3)
net.load_state_dict(ck["state"])
net.eval()
FAM = ("led", "diode")


def run(rgb):
    blob, r, (left, top) = _letterbox(rgb, det.imgsz)
    o = det.session.run(None, {det.session.get_inputs()[0].name: blob})[0]
    return [
        (
            classes[ci],
            s,
            ((box - np.array([left, top, left, top])) / r).tolist(),
            classes[ai] if ai >= 0 else None,
            a,
        )
        for ci, s, box, ai, a in decode(o, classes, 0.05, 0.5)
    ]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


TILES = sys.argv[1] == "tiles"
OTHER = len(sys.argv) > 2
rows = []
gt_n = {"led": 0, "diode": 0}
n_img = 0
for img in sorted((root / "images" / "val").iterdir()):
    n_img += 1
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(img)).convert("RGB"))
    H, W = rgb.shape[:2]
    gts = []
    for ln in (root / "labels" / "val" / (img.stem + ".txt")).read_text().split("\n"):
        if ln.split() and ln.split()[0] in ("3", "4"):
            c, cx, cy, w, h = ln.split()
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            gts.append(
                ("led" if c == "3" else "diode", [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            )
            gt_n[gts[-1][0]] += 1
    dets = run(rgb)
    if TILES:
        ov = 0.2
        if W >= H:
            tw, th = int(W * (0.5 + ov / 2)), H
            spots = [(0, 0), (W - tw, 0)]
        else:
            tw, th = W, int(H * (0.5 + ov / 2))
            spots = [(0, 0), (0, H - th)]
        for x0, y0 in spots:
            dets += [
                (c, s, [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], a_, a)
                for c, s, b, a_, a in run(rgb[y0 : y0 + th, x0 : x0 + tw])
            ]
    props = sorted(
        [(d[1] if d[0] in FAM else d[4], d) for d in dets if (d[0] in FAM) or (d[3] in FAM)]
        + (
            [
                (0.06, d)
                for d in dets
                if OTHER and d[0] == "other" and d[1] >= 0.5 and d[3] not in FAM
            ]
        ),
        key=lambda t: -t[0],
    )
    kept = []
    for fs, d in props:
        if fs >= 0.05 and all(iou(d[2], k[1][2]) <= 0.5 for k in kept):
            kept.append((fs, d))
    if kept:
        pil = Image.fromarray(rgb)
        crops = np.stack(
            [square_crop(pil, tuple(max(0, v) for v in d[2]), 0.25, 96) for _, d in kept]
        )
        with torch.no_grad():
            P = torch.softmax(net(to_tensor(crops)), 1).numpy()
    else:
        P = []
    used = set()
    for (fs, d), p in zip(kept, P):
        best = max(((iou(d[2], g[1]), gi) for gi, g in enumerate(gts)), default=(0, -1))
        m = gts[best[1]][0] if best[0] >= 0.5 and best[1] not in used else None
        if m:
            used.add(best[1])
        rows.append((fs, p, m))


def policy(floor, hi=0.45, band=0.15):
    o = {
        "led": {"acc_led": 0, "ask": 0, "acc_diode": 0},
        "diode": {"acc_led": 0, "ask": 0, "acc_diode": 0},
    }
    fal = 0
    q = 0
    for fs, (pd, pl, pn), m in rows:
        if fs < floor or pn >= 0.5:
            continue
        call = (
            "acc_led"
            if fs >= hi and pl >= 0.5 + band and pl > pd
            else "acc_diode"
            if fs >= hi and pd >= 0.5 + band and pd > pl
            else "ask"
        )
        if call == "ask":
            q += 1
        if m:
            o[m][call] += 1
        elif call == "acc_led":
            fal += 1
    L = o["led"]
    r = (L["acc_led"] + L["ask"]) / gt_n["led"]
    print(
        f"floor {floor}: LED {L} right-or-asked {r:.2f} | diodes accepted as LED {o['diode']['acc_led']} | false LEDs accepted on non-LED/diode boxes {fal} | questions {q / n_img:.2f}/photo"
    )


print("mode", sys.argv[1], "photos", n_img, gt_n)
for f in (0.45, 0.25, 0.15, 0.05):
    policy(f)
