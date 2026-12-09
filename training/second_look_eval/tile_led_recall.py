import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, "apps/api")
from app.perception.detect import Detector, _letterbox, decode

root = Path("data/cghd_yolo")
det = Detector.load()
classes = det.classes


def run(rgb):
    blob, r, (left, top) = _letterbox(rgb, det.imgsz)
    o = det.session.run(None, {det.session.get_inputs()[0].name: blob})[0]
    out = []
    for ci, s, box, ai, a in decode(o, classes, 0.05, 0.5):
        out.append(
            (
                classes[ci],
                s,
                ((box - np.array([left, top, left, top])) / r).tolist(),
                classes[ai] if ai >= 0 else None,
                a,
            )
        )
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


res = {"full": [0, 0], "tiles": [0, 0], "both": [0, 0]}
fp = {"full": 0, "tiles": 0, "both": 0}
t_tiles = []
for img in sorted((root / "images" / "val").iterdir()):
    lab = (root / "labels" / "val" / (img.stem + ".txt")).read_text().split("\n")
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(img)).convert("RGB"))
    H, W = rgb.shape[:2]
    gts = []
    for ln in lab:
        if ln.startswith("3 "):
            _, cx, cy, w, h = map(float, ln.split())
            gts.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    if not gts:
        continue
    full = run(rgb)
    t0 = time.time()
    tiles = []
    ov = 0.2
    if W >= H:
        tw, th = int(W * (0.5 + ov / 2)), H
        spots = [(0, 0), (W - tw, 0)]
    else:
        tw, th = W, int(H * (0.5 + ov / 2))
        spots = [(0, 0), (0, H - th)]
    for x0, y0 in spots:
        if True:
            for c, s, b, a_, a in run(rgb[y0 : y0 + th, x0 : x0 + tw]):
                tiles.append((c, s, [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], a_, a))
    t_tiles.append(time.time() - t0)
    sets = {"full": full, "tiles": tiles, "both": full + tiles}
    for k, dets in sets.items():
        leds = [d for d in dets if d[0] == "led" and d[1] >= 0.45]
        for g in gts:
            res[k][1] += 1
            res[k][0] += any(iou(d[2], g) >= 0.5 for d in leds)
        fp[k] += sum(1 for d in leds if not any(iou(d[2], g) >= 0.5 for g in gts))
for k in res:
    print(
        f"{k:6s}: LEDs found {res[k][0]}/{res[k][1]} = {res[k][0] / res[k][1]:.2f}; LED boxes not matching a true LED (only on photos with LEDs, before dedup): {fp[k]}"
    )
print(f"tiling time per photo (4 extra passes): {np.median(t_tiles):.2f} s median")
