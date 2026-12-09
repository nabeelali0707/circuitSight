import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, ".")
from training.second_look_crops import square_crop
from training.second_look_train import SmallNet, to_tensor

raw = json.loads(Path(sys.argv[1]).read_text())
FLOOR = float(sys.argv[2])
ck = torch.load("data/second_look_led_diode_none/model.pt")
net = SmallNet(3)
net.load_state_dict(ck["state"])
net.eval()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


props_all = []  # (name, family_score, p_led, matched_gt_class or None, gt_id)
gt_total = {"led": 0, "diode": 0}
gt_ids = {}
for name, r in raw.items():
    gts = [g for g in r["gts"] if g[0] in ("led", "diode")]
    for gi, g in enumerate(gts):
        gt_total[g[0]] += 1
        gt_ids[(name, gi)] = g[0]
    props = [
        (d[1] if d[0] in ("led", "diode") else d[4], d)
        for d in r["dets"]
        if (d[0] in ("led", "diode") and d[1] >= FLOOR)
        or (d[3] in ("led", "diode") and d[4] >= FLOOR)
    ]
    props.sort(key=lambda t: -t[0])
    kept = []
    for fs, d in props:
        if all(iou(d[2], k[1][2]) <= 0.5 for k in kept):
            kept.append((fs, d))
    if not kept:
        continue
    img = ImageOps.exif_transpose(Image.open(f"data/cghd_yolo/images/val/{name}")).convert("RGB")
    crops = np.stack([square_crop(img, tuple(max(0, v) for v in d[2]), 0.25, 96) for _, d in kept])
    with torch.no_grad():
        pl = torch.softmax(net(to_tensor(crops)), 1).numpy()
    for (fs, d), p in zip(kept, pl):
        best = max(((iou(d[2], g[1]), gi) for gi, g in enumerate(gts)), default=(0, -1))
        props_all.append((name, fs, p, best[1] if best[0] >= 0.5 else None))
print("GT:", gt_total, "kept proposals:", len(props_all))


def run(thr, gate, ask):
    out = {"led": [0, 0, 0, 0, 0], "diode": [0, 0, 0, 0, 0]}  # led, diode, ask, none, missing
    fl = {"led": 0, "diode": 0, "ask": 0}
    for name, fs, p, gi in props_all:
        if fs < gate:
            continue
        pd, pl, pn = p
        if pn >= thr:
            call = "none"
        elif pl >= 0.5 + ask and pl > pd:
            call = "led"
        elif pd >= 0.5 + ask and pd > pl:
            call = "diode"
        else:
            call = "ask"
        if gi is None:
            if call != "none":
                fl[call] += 1
            continue
        out[gt_ids[(name, gi)]][["led", "diode", "ask", "none"].index(call)] += 1
    for k in out:
        out[k][4] = gt_total[k] - sum(out[k][:4])
    return out, fl


def policy(hi_gate, floor, band=0.15, none_thr=0.5):
    """Accept only detector-confident, classifier-confident calls; ask about the rest; drop 'none'."""
    led = {"accepted_led": 0, "asked": 0, "accepted_diode": 0, "dropped": 0}
    dio = {"accepted_led": 0, "asked": 0, "accepted_diode": 0, "dropped": 0}
    false_acc_led = false_asks = 0
    for name, fs, p, gi in props_all:
        if fs < floor:
            continue
        pd, pl, pn = p
        if pn >= none_thr:
            call = "dropped"
        elif fs >= hi_gate and pl >= 0.5 + band and pl > pd:
            call = "accepted_led"
        elif fs >= hi_gate and pd >= 0.5 + band and pd > pl:
            call = "accepted_diode"
        else:
            call = "asked"
        if gi is None:
            if call == "accepted_led":
                false_acc_led += 1
            if call == "asked":
                false_asks += 1
            continue
        (led if gt_ids[(name, gi)] == "led" else dio)[call] += 1
    return led, dio, false_acc_led, false_asks


n_img = len(raw)
print(f"images {n_img}; GT LED 60, GT diode 740")
for hi_gate, floor in ((0.45, 0.45), (0.45, 0.25), (0.45, 0.15), (0.45, 0.05)):
    led, dio, fa, fk = policy(hi_gate, floor)
    right = led["accepted_led"] + led["asked"]
    q = led["asked"] + dio["asked"] + fk
    print(
        f"accept>={hi_gate} floor {floor}: LED {led} -> right-or-asked {right}/60 = {right / 60:.2f} | diode asked {dio['asked']} accepted_as_led {dio['accepted_led']} | false accepted LED {fa}+{dio['accepted_led']} | questions {q} = {q / n_img:.2f}/photo"
    )
