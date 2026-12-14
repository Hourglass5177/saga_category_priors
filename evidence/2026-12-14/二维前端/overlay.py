"""Overlay one front-end's masks (with names) on a frame, GT small objects outlined in white.

    python overlay.py <pred_dir> <object_masks_dir> <images_dir> <scene> <frame> <out.png> [names...]
Only masks whose name is in ``names`` are drawn when names are given.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as rle

pred, gt_dir, images, scene, frame, out = sys.argv[1:7]
only = set(sys.argv[7:])
data = json.loads((Path(pred) / scene / f"{frame}.json").read_text(encoding="utf-8"))
image = cv2.imread(str(Path(images) / f"{frame}.jpg"))
H, W = data["size"]
image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
canvas = image.copy()
rng = np.random.default_rng(0)
labels = []
for item in data["masks"]:
    if only and item["name"] not in only:
        continue
    m = rle.decode(item["rle"]).astype(bool)
    colour = rng.integers(60, 255, 3)
    canvas[m] = (0.45 * canvas[m] + 0.55 * colour).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs):
        labels.append((int(xs.min()), int(ys.min()) + 12, f'{item["name"]} {item["score"]:.2f}', colour))
gt = np.load(Path(gt_dir) / f"{scene}.npz")
objects = json.loads(str(gt["objects"]))
gmap = gt[frame].astype(np.int64)
for k, obj in enumerate(objects):
    if not obj.get("small", True) or not (gmap == k).any():
        continue
    contours, _ = cv2.findContours((gmap == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (255, 255, 255), 1)
for x, y, text, colour in labels:
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, tuple(int(c) for c in colour), 1)
cv2.imwrite(out, np.concatenate([image, canvas], axis=1))
print(out, len(labels), "masks drawn")
