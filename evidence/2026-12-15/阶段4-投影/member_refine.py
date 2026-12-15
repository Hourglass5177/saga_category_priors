"""Membership variants with perfect association (GT masks grouped by GT object), small objects, vertex IoU
as the evaluator sees it. Seeds = Gaussians in the object's masks in >= t of the views; then
  base    : ratio >= 0.5 + 5 cm spread to unobserved Gaussians (current)
  feat-s  : grow from the seeds over a 3 cm radius graph, keeping Gaussians whose SAGA contrastive
            feature (scale-gated) has cosine >= s to the seed mean; stop at the class size prior box"""
import json, sys
from pathlib import Path
import numpy as np, torch
from plyfile import PlyData
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
sys.path.insert(0, ".")
from category_priors.size_prior import PriorTable, robust_extents
from category_priors.taxonomy import load_taxonomy

cache, gt_dir, masks, work, scenes = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), json.loads(Path(sys.argv[5]).read_text())["scenes"]
classes = tuple(c.lower() for c in load_taxonomy().canonical_classes)
prior = PriorTable("configs/priors/scannetpp-v3-holdout.json", classes, mode="class", seed=0, gate="range", tau=2.0)
res = {}
def add(name, v): res.setdefault(name, []).append(v)
for scene in scenes:
    d = np.load(cache / f"{scene}.npz"); xyz = d["xyz"]; n_g = len(xyz)
    ply = PlyData.read(str(work / scene / "contrastive_feature_point_cloud.ply"))["vertex"]
    feat = np.stack([ply[f"f_{i}"] for i in range(32)], 1).astype(np.float32)
    assert len(feat) == n_g
    gate_net = torch.nn.Sequential(torch.nn.Linear(1, 32, bias=True), torch.nn.Sigmoid())
    gate_net.load_state_dict(torch.load(work / scene / "scale_gate.pt", map_location="cpu"))
    feat = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-9)
    off, ids, frame, obj = d["mask_off"], d["mask_ids"], d["mask_frame"], d["mask_obj"]
    n_f = len(d["frames"])
    vis = csr_matrix((np.ones(len(d["vis_ids"]), np.float32), d["vis_ids"], d["vis_off"]), shape=(n_f, n_g)).tocsc()
    objects = json.loads(str(np.load(masks / f"{scene}.npz")["objects"]))
    g = np.load(gt_dir / f"{scene}.npz"); coords, inst = g["coords"], g["instance"]
    vd, vn = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1); okv = np.isfinite(vd)
    observed = d["observed"]
    obs_i, hid_i = np.nonzero(observed)[0], np.nonzero(~observed)[0]
    hd, hn = cKDTree(xyz[obs_i]).query(xyz[hid_i], k=1, distance_upper_bound=0.05, workers=-1); hok = np.isfinite(hd)
    h_src, h_dst = obs_i[hn[hok]], hid_i[hok]
    tree = cKDTree(xyz)
    ef = np.repeat(frame, np.diff(off)); eo = np.repeat(obj, np.diff(off))
    def viou(pred, vert):
        on = np.zeros(len(coords), bool); on[okv] = pred[vn[okv]]
        return (on & vert).sum() / max((on | vert).sum(), 1)
    for k in np.unique(obj):
        o = objects[k]
        if not o["small"]:
            continue
        vert = inst == o["gt_instance"]
        sel = eo == k
        key = np.unique(ef[sel].astype(np.int64) * n_g + ids[sel])
        cand, hits = np.unique(key % n_g, return_counts=True)
        mf = np.unique(frame[obj == k])
        seen = np.asarray(vis[:, cand][mf].sum(0)).ravel()
        ratio = hits / np.maximum(seen, 1)
        base = np.zeros(n_g, bool); base[cand[ratio >= 0.5]] = True; base[h_dst[base[h_src]]] = True
        add("base", viou(base, vert))
        seeds = cand[ratio >= 0.7]
        if len(seeds) < 3:
            seeds = cand[ratio >= 0.5]
        if len(seeds) == 0:
            for s in ("feat", "geo"): add(s, 0.0)
            continue
        entry = prior.table.get(o["class"])
        limit = np.exp(entry[0][0]) * 2.0 if entry is not None else 1.0      # tau x mean longest extent
        centre = np.median(xyz[seeds], 0)
        ext = robust_extents(xyz[seeds]); scale = float(np.linalg.norm(ext))
        gate = gate_net(torch.tensor([[scale]], dtype=torch.float32)).detach().numpy()[0]
        fg = feat * gate; fg /= np.maximum(np.linalg.norm(fg, axis=1, keepdims=True), 1e-9)
        mean = fg[seeds].mean(0); mean /= np.linalg.norm(mean)
        near = np.array(tree.query_ball_point(centre, limit / 2 + 0.05))
        sim = fg[near] @ mean
        seed_sim = np.percentile(fg[seeds] @ mean, 10)
        for name, thr in (("feat0.5", 0.5), ("feat0.7", 0.7), ("feat0.8", 0.8), ("feat0.9", 0.9), ("featP10", seed_sim)):
            ok = near[sim >= thr]
            # connected to the seeds over a 3 cm graph
            member = np.zeros(n_g, bool); member[ok] = True; member[seeds] = True
            sub = np.nonzero(member)[0]
            t2 = cKDTree(xyz[sub]); pairs = t2.query_pairs(0.03, output_type="ndarray")
            from scipy.sparse.csgraph import connected_components
            adj = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(sub), len(sub)))
            _, comp = connected_components(adj, directed=False)
            keep_c = np.unique(comp[np.isin(sub, seeds)])
            pred = np.zeros(n_g, bool); pred[sub[np.isin(comp, keep_c)]] = True
            add(name, viou(pred, vert))
            p2 = pred | base
            add(name + "+base", viou(p2, vert))
        geo = np.zeros(n_g, bool); geo[near] = True
        add("box-all", viou(geo, vert))
for name, v in res.items():
    v = np.array(v)
    print(f"{name:14s} n {len(v)} vertex IoU mean {v.mean():.3f} med {np.median(v):.2f} >=0.5 {np.mean(v >= .5):.2f} >=0.75 {np.mean(v >= .75):.2f}")
