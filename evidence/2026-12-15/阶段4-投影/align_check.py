"""Do the Gaussians of a GT object (nearest GT vertex <= 5 cm) project inside its GT mask?
Offset between the projected centroid and the mask centroid, in pixels of the mask image."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
cache, gt_dir, masks, scenes = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text())["scenes"]
for scene in scenes:
    d = np.load(cache / f"{scene}.npz"); xyz = d["xyz"]
    m = np.load(masks / f"{scene}.npz"); objects = json.loads(str(m["objects"]))
    g = np.load(gt_dir / f"{scene}.npz")
    dist, near = cKDTree(g["coords"]).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    ok = np.isfinite(dist)
    lab = np.full(len(xyz), -1); lab[ok] = g["instance"][near[ok]]
    frames = list(d["frames"])
    inside, offs = [], []
    for f, name in enumerate(frames):
        idx = m[name]; H, W = idx.shape
        P = d["proj"][f]
        h = np.c_[xyz, np.ones(len(xyz))] @ P
        w = h[:, 3]
        col = ((h[:, 0] / w + 1) * W - 1) * 0.5; row = ((h[:, 1] / w + 1) * H - 1) * 0.5
        for k in np.unique(idx[idx >= 0]):
            o = objects[k]
            if not o["small"]:
                continue
            sel = (lab == o["gt_instance"]) & (w > 0.05)
            c, r = col[sel], row[sel]
            inb = (c >= 0) & (c < W) & (r >= 0) & (r < H)
            if inb.sum() < 5:
                continue
            ci, ri = np.round(c[inb]).astype(int).clip(0, W - 1), np.round(r[inb]).astype(int).clip(0, H - 1)
            mk = idx == k
            if mk.sum() < 50:
                continue
            inside.append((idx[ri, ci] == k).mean())
            yy, xx = np.nonzero(mk)
            offs.append((c[inb].mean() - xx.mean(), r[inb].mean() - yy.mean()))
    offs = np.array(offs)
    print(scene, "mask image", idx.shape, "pairs", len(inside), "inside med %.2f" % np.median(inside),
          "centroid offset px med dx %.1f dy %.1f |d| %.1f" % (np.median(offs[:, 0]), np.median(offs[:, 1]), np.median(np.hypot(*offs.T))))
