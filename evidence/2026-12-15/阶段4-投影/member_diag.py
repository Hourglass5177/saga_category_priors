"""Membership loss with perfect association: for each GT object (its GT masks grouped), compare the
Gaussians the lift keeps (ratio >= t over the views with a mask of it) to the 3D-perfect set
(Gaussians whose nearest GT vertex, <= 5 cm, is on the object). Vertex-level IoU as the evaluator sees it."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

cache, gt_dir, masks, scenes = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text())["scenes"]
ts = (0.2, 0.3, 0.5, 0.7)
rows = []
for scene in scenes:
    d = np.load(cache / f"{scene}.npz")
    xyz, n_g = d["xyz"], len(d["xyz"])
    off, ids, frame, obj = d["mask_off"], d["mask_ids"], d["mask_frame"], d["mask_obj"]
    n_f = len(d["frames"])
    w_all = d["mask_w"] if "mask_w" in d.files else np.ones(len(ids), np.float32)
    vis_w = d["vis_w"] if "vis_w" in d.files else np.ones(len(d["vis_ids"]), np.float32)
    vis = csr_matrix((vis_w, d["vis_ids"], d["vis_off"]), shape=(n_f, n_g)).tocsc()
    objects = json.loads(str(np.load(masks / f"{scene}.npz")["objects"]))
    g = np.load(gt_dir / f"{scene}.npz")
    coords, sem, inst = g["coords"], g["semantic"], g["instance"]
    dist, near = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    okg = np.isfinite(dist)
    vd, vn = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
    okv = np.isfinite(vd)
    observed = d["observed"]
    obs_i, hid_i = np.nonzero(observed)[0], np.nonzero(~observed)[0]
    hd, hn = cKDTree(xyz[obs_i]).query(xyz[hid_i], k=1, distance_upper_bound=0.05, workers=-1)
    hok = np.isfinite(hd)
    h_src, h_dst = obs_i[hn[hok]], hid_i[hok]
    ef = np.repeat(frame, np.diff(off)).astype(np.int64)
    eo = np.repeat(obj, np.diff(off))
    for k in np.unique(obj):
        sel = eo == k
        gg, ff, ww = ids[sel], ef[sel], w_all[sel]
        key = ff * n_g + gg
        o = np.lexsort((-ww, key)); first = np.ones(len(o), bool); first[1:] = key[o][1:] != key[o][:-1]
        gg, ww = gg[o][first], ww[o][first]
        cand, inv = np.unique(gg, return_inverse=True)
        hits = np.bincount(inv, weights=ww)
        mf = np.unique(frame[obj == k])
        seen = np.asarray(vis[:, cand][mf].sum(0)).ravel()
        ratio = hits / np.maximum(seen, 1e-12)
        gid = objects[k]["gt_instance"]
        truth = np.zeros(n_g, bool); truth[okg] = inst[near[okg]] == gid
        vert = inst == gid
        row = {"scene": scene, "obj": int(k), "class": objects[k]["class"], "small": objects[k]["small"],
               "views": len(mf), "truth_g": int(truth.sum()), "cand": len(cand),
               "cand_recall": float(truth[cand].sum() / max(truth.sum(), 1))}
        for t in ts:
            pred = np.zeros(n_g, bool); pred[cand[ratio >= t]] = True
            pred[h_dst[pred[h_src]]] = True
            tp = (pred & truth).sum()
            on = np.zeros(len(coords), bool); on[okv] = pred[vn[okv]]
            row[f"p{t}"] = float(tp / max(pred.sum(), 1)); row[f"r{t}"] = float(tp / max(truth.sum(), 1))
            row[f"viou{t}"] = float((on & vert).sum() / max((on | vert).sum(), 1))
            row[f"vp{t}"] = float((on & vert).sum() / max(on.sum(), 1)); row[f"vr{t}"] = float((on & vert).sum() / max(vert.sum(), 1))
        allc = np.zeros(n_g, bool); allc[cand] = True; allc[h_dst[allc[h_src]]] = True
        on = np.zeros(len(coords), bool); on[okv] = allc[vn[okv]]
        row["v_cand_recall"] = float((on & vert).sum() / max(vert.sum(), 1))
        nearest_obs = np.zeros(len(coords), bool); nearest_obs[okv] = observed[vn[okv]]
        row["v_nearest_observed"] = float((nearest_obs & vert).sum() / max(vert.sum(), 1))
        row["v_mapped"] = float((okv & vert).sum() / max(vert.sum(), 1))
        rows.append(row)
out = Path(sys.argv[5]); out.write_text(json.dumps(rows))
for grp, f in (("small", lambda r: r["small"]), ("large", lambda r: not r["small"])):
    rs = [r for r in rows if f(r)]
    print(f"{grp}: {len(rs)} objects, candidate recall med {np.median([r['cand_recall'] for r in rs]):.2f}; vertex: cand recall {np.median([r['v_cand_recall'] for r in rs]):.2f}, nearest Gaussian observed {np.median([r['v_nearest_observed'] for r in rs]):.2f}, mapped {np.median([r['v_mapped'] for r in rs]):.2f}")
    for t in ts:
        p = np.median([r[f'p{t}'] for r in rs]); rc = np.median([r[f'r{t}'] for r in rs]); vi = [r[f'viou{t}'] for r in rs]
        print(f"  t={t}: precision med {p:.2f} recall med {rc:.2f} | vertex P {np.median([r[f'vp{t}'] for r in rs]):.2f} R {np.median([r[f'vr{t}'] for r in rs]):.2f} IoU med {np.median(vi):.2f}, >=0.5 {np.mean(np.array(vi) >= .5):.2f}, >=0.25 {np.mean(np.array(vi) >= .25):.2f}")
