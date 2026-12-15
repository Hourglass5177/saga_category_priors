"""3D ceiling: every Gaussian takes the GT instance of its nearest GT vertex (within 5 cm)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, ".")
from category_priors.prediction_finalization import finalize_prediction, prediction_output_payload, write_prediction_output_atomic
from category_priors.taxonomy import load_taxonomy

cache, gt_dir, scenes, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
classes = [c.lower() for c in load_taxonomy().canonical_classes]
for scene in json.loads(scenes.read_text())["scenes"]:
    d = np.load(cache / f"{scene}.npz")
    g = np.load(gt_dir / f"{scene}.npz")
    sem, inst = g["semantic"], g["instance"]
    dist, near = cKDTree(g["coords"]).query(d["xyz"], k=1, distance_upper_bound=0.05, workers=-1)
    ok = np.isfinite(dist)
    labels = np.full(len(d["xyz"]), -1, np.int64)
    ratios = {}
    for k in np.unique(inst[sem >= 0]):
        obj = (inst == k) & (sem >= 0)
        c = int(np.bincount(sem[obj]).argmax())
        sel = np.zeros(len(labels), bool)
        sel[ok] = obj[near[ok]]
        if sel.sum() < 3:
            continue
        raw = len(ratios)
        labels[sel] = raw
        row = np.zeros(len(classes)); row[c] = 1.0
        ratios[raw] = row
    fin = finalize_prediction(point_labels=labels, xyz_scene=d["xyz"], is_big_gaussian=d["big"], vote_ratios_by_raw=ratios,
                              class_names=classes, selected_classes=classes, label_threshold=0.0)
    write_prediction_output_atomic(out / scene / "output.json", prediction_output_payload(fin, is_big_gaussian=d["big"], is_transparent_gaussian=d["transparent"]))
    print(scene, len(ratios), flush=True)
