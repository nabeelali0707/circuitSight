"""Cache raw detections (floor 0.05) of the current model on the CGHD val split."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, "apps/api")
from app.perception.detect import Detector, _letterbox, decode

root = Path("data/cghd_yolo")
det = Detector.load()
classes = det.classes
out = {}
imgs = sorted((root / "images" / "val").iterdir())
for n, img in enumerate(imgs):
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(img)).convert("RGB"))
    H, W = rgb.shape[:2]
    blob, r, (left, top) = _letterbox(rgb, det.imgsz)
    o = det.session.run(None, {det.session.get_inputs()[0].name: blob})[0]
    dets = []
    for ci, s, box, ai, a in decode(o, classes, 0.05, 0.5):
        x1, y1, x2, y2 = ((box - np.array([left, top, left, top])) / r).tolist()
        dets.append(
            [
                classes[ci],
                round(s, 4),
                [x1, y1, x2, y2],
                classes[ai] if ai >= 0 else None,
                round(a, 4),
            ]
        )
    gts = []
    for ln in (root / "labels" / "val" / (img.stem + ".txt")).read_text().split("\n"):
        if ln.strip():
            c, cx, cy, w, h = ln.split()
            c, cx, cy, w, h = int(c), float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            gts.append([classes[c], [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]])
    out[img.name] = {"dets": dets, "gts": gts}
    if n % 60 == 0:
        print(n, img.name, flush=True)
Path(sys.argv[1]).write_text(json.dumps(out))
print("done", len(out))
