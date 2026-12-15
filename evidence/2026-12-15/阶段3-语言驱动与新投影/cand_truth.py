"""Dev check of VLM verdicts: is each candidate really on a GT object of its (final) class?"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, ".")
from category_priors.taxonomy import load_taxonomy

cache, cand_dir, gt_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
verdict_dirs = [Path(p) for p in sys.argv[5:]]
scenes = json.loads(Path(sys.argv[4]).read_text())["scenes"]
classes = [c.lower() for c in load_taxonomy().canonical_classes]
rows = []
for scene in scenes:
    cz = np.load(cache / f"{scene}.npz")
    xyz = cz["xyz"]
    if "observed" in cz.files:
        observed = cz["observed"]
    else:
        observed = np.zeros(len(xyz), bool)
        observed[cz["vis_ids"]] = True
    obs, hidden = np.nonzero(observed)[0], np.nonzero(~observed)[0]
    hd, hn = cKDTree(xyz[obs]).query(xyz[hidden], k=1, distance_upper_bound=0.05, workers=-1)
    hok = np.isfinite(hd)
    h_src, h_dst = obs[hn[hok]], hidden[hok]          # hidden Gaussian takes its nearest observed one
    g = np.load(gt_dir / f"{scene}.npz")
    coords, sem, inst = g["coords"], g["semantic"], g["instance"]
    dist, near = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
    ok = np.isfinite(dist)
    cands = json.loads((cand_dir / f"{scene}.json").read_text())["instances"]
    # Gaussian ids are not in the candidate file: rebuild membership from the merge (same settings)
    members = np.load(cand_dir / f"{scene}.members.npz")
    verdicts = [json.loads((v / f"{scene}.json").read_text()) for v in verdict_dirs]
    for c in cands:
        gauss = members[str(c["id"])]
        gauss = np.concatenate([gauss, h_dst[np.isin(h_src, gauss)]])   # as merge_scene's spread
        on = np.zeros(len(coords), bool)
        on[ok] = np.isin(near[ok], gauss)
        best = {}
        for k in np.unique(inst[on]):
            if k < 0:
                continue
            obj = inst == k
            iou = (on & obj).sum() / (on | obj).sum()
            cl = classes[int(np.bincount(sem[obj][sem[obj] >= 0]).argmax())] if (sem[obj] >= 0).any() else None
            best[cl] = max(best.get(cl, 0), iou)
        row = {"scene": scene, "id": c["id"], "class": c["class"], "iou_own": round(best.get(c["class"], 0), 3),
               "best": max(best.items(), key=lambda t: t[1]) if best else None}
        for i, v in enumerate(verdicts):
            a = v.get(str(c["id"]))
            final = None if a is None else (a["class_in"] if a.get("match") else a["class"])
            row[f"v{i}"] = final
            row[f"v{i}_iou"] = round(best.get(final, 0), 3) if final else None
        rows.append(row)
n = len(rows)
true = [r for r in rows if r["iou_own"] >= 0.25]
print(f"{n} candidates, {len(true)} on an own-class GT object (IoU>=0.25)")
for i in range(len(verdict_dirs)):
    kept = [r for r in rows if r[f"v{i}"]]
    good = [r for r in kept if r[f"v{i}_iou"] >= 0.25]
    relab = [r for r in kept if r[f"v{i}"] != r["class"]]
    print(f"{verdict_dirs[i].name}: kept {len(kept)}, correct {len(good)} ({len(good)/max(len(kept),1):.0%}), "
          f"own-class true kept {sum(1 for r in true if r[f'v{i}'] == r['class'])}/{len(true)}, "
          f"relabelled {len(relab)} (correct {sum(1 for r in relab if r[f'v{i}_iou'] >= 0.25)})")
Path(sys.argv[2], "truth.json").write_text(json.dumps(rows, indent=0, default=str))
