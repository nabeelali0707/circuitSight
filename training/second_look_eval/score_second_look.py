import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps
sys.path.insert(0, ".")
from training.second_look_train import SmallNet, to_tensor
from training.second_look_crops import square_crop
raw = json.loads(Path(sys.argv[1]).read_text()); FLOOR = float(sys.argv[2])
ck = torch.load("data/second_look_led_diode_none/model.pt"); net = SmallNet(3); net.load_state_dict(ck["state"]); net.eval()
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

props_all = []  # (name, family_score, p_led, matched_gt_class or None, gt_id)
gt_total = {"led": 0, "diode": 0}; gt_ids = {}
for name, r in raw.items():
    gts = [g for g in r["gts"] if g[0] in ("led", "diode")]
    for gi, g in enumerate(gts): gt_total[g[0]] += 1; gt_ids[(name, gi)] = g[0]
    props = [(d[1] if d[0] in ("led","diode") else d[4], d) for d in r["dets"] if (d[0] in ("led","diode") and d[1] >= FLOOR) or (d[3] in ("led","diode") and d[4] >= FLOOR)]
    props.sort(key=lambda t: -t[0]); kept = []
    for fs, d in props:
        if all(iou(d[2], k[1][2]) <= 0.5 for k in kept): kept.append((fs, d))
    if not kept: continue
    img = ImageOps.exif_transpose(Image.open(f"data/cghd_yolo/images/val/{name}")).convert("RGB")
    crops = np.stack([square_crop(img, tuple(max(0, v) for v in d[2]), 0.25, 96) for _, d in kept])
    with torch.no_grad(): pl = torch.softmax(net(to_tensor(crops)), 1).numpy()
    for (fs, d), p in zip(kept, pl):
        best = max(((iou(d[2], g[1]), gi) for gi, g in enumerate(gts)), default=(0, -1))
        props_all.append((name, fs, p, best[1] if best[0] >= 0.5 else None))
print("GT:", gt_total, "kept proposals:", len(props_all))
def run(thr, gate, ask):
    out = {"led": [0,0,0,0,0], "diode": [0,0,0,0,0]}  # led, diode, ask, none, missing
    fl = {"led":0,"diode":0,"ask":0}
    for name, fs, p, gi in props_all:
        if fs < gate: continue
        pd, pl, pn = p
        if pn >= thr: call = "none"
        elif pl >= 0.5 + ask and pl > pd: call = "led"
        elif pd >= 0.5 + ask and pd > pl: call = "diode"
        else: call = "ask"
        if gi is None:
            if call != "none": fl[call] += 1
            continue
        out[gt_ids[(name, gi)]][["led","diode","ask","none"].index(call)] += 1
    for k in out: out[k][4] = gt_total[k] - sum(out[k][:4])
    return out, fl
print("GT led -> [led, diode, ask, rejected, no proposal]; false proposals kept as led/diode/ask")
for gate in (0.05, 0.15, 0.25, 0.45):
    for thr, ask in ((0.5, 0.0), (0.5, 0.15), (0.7, 0.15)):
        o, fl = run(thr, gate, ask)
        print(f"gate {gate} none>={thr} ask+-{ask}: LED {o['led']} | diode->led {o['diode'][0]} ask {o['diode'][2]} rej {o['diode'][3]} | false {fl}")
