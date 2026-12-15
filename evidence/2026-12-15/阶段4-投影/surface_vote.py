"""Surface-vote lift (diagnosis with GT masks, perfect association): every pixel of a view is
back-projected with the rendered depth and votes for its nearest Gaussian (<= r) -- the same
nearest-Gaussian mapping the evaluator applies to GT vertices. A Gaussian joins object k when, over
the views with a mask of k, >= t of the pixels that land on it lie in k's mask."""
import json, sys
from argparse import ArgumentParser
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, ".")
from arguments import ModelParams, PipelineParams
from gaussian_renderer import render_with_depth
from postprocess import _load_cameras
from scene.gaussian_model import GaussianModel

root, gt_dir, masks, scenes, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text())["scenes"], Path(sys.argv[5])
R, STRIDE = 0.03, 1
res = {}
for scene in scenes:
    base = root / scene
    p = ArgumentParser(); ModelParams(p), PipelineParams(p)
    a = p.parse_args(["--sh_degree", "3", "--images_path", str(base / "fastRecon/dense/sparse/0/images"),
                      "--sparse_path", str(base / "fastRecon/dense/sparse/0"),
                      "--point_cloud_path", str(base / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")])
    gs = GaussianModel(3); gs.load_ply(a.point_cloud_path)
    xyz = gs.get_xyz.detach().cpu().numpy(); n_g = len(xyz)
    tree = cKDTree(xyz)
    m = np.load(masks / f"{scene}.npz"); objects = json.loads(str(m["objects"]))
    bg = torch.zeros(3, device="cuda")
    F, G, K = [], [], []
    for f, cam in enumerate(_load_cameras(a)):
        if cam.image_name not in m.files:
            continue
        idx = m[cam.image_name]
        with torch.no_grad():
            depth = render_with_depth(cam, gs, a, bg)["depth"].squeeze().cpu().numpy()
        H, W = depth.shape
        if idx.shape != (H, W):
            raise SystemExit(f"mask {idx.shape} vs depth {depth.shape}")
        v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
        z = depth[v, u]; ok = z > 0.05
        v, u, z = v[ok], u[ok], z[ok]
        x = ((2 * u + 1) / W - 1) * z * np.tan(cam.FoVx / 2)
        y = ((2 * v + 1) / H - 1) * z * np.tan(cam.FoVy / 2)
        Winv = np.linalg.inv(cam.world_view_transform.cpu().double().numpy())
        pw = (np.c_[x, y, z, np.ones_like(z)] @ Winv)[:, :3]
        d, g = tree.query(pw, k=1, distance_upper_bound=R, workers=-1)
        hit = np.isfinite(d)
        F.append(np.full(hit.sum(), f, np.int32)); G.append(g[hit].astype(np.int64)); K.append(idx[v[hit], u[hit]].astype(np.int32))
    F, G, K = np.concatenate(F), np.concatenate(G), np.concatenate(K)
    np.savez_compressed(out / f"{scene}.votes.npz", F=F, G=G, K=K)
    # per (frame, Gaussian) totals
    fg = F.astype(np.int64) * n_g + G
    tot_key, tot = np.unique(fg, return_counts=True)
    g = np.load(gt_dir / f"{scene}.npz"); coords, inst = g["coords"], g["instance"]
    vd, vn = tree.query(coords, k=1, distance_upper_bound=0.05, workers=-1); okv = np.isfinite(vd)
    for k in np.unique(K[K >= 0]):
        o = objects[k]
        vert = inst == o["gt_instance"]
        mf = np.unique(F[K == k])
        in_k = K == k
        kk, kc = np.unique(fg[in_k], return_counts=True)
        member_rows = np.isin(tot_key // n_g, mf)
        tg = tot_key[member_rows] % n_g
        denom = np.bincount(tg, weights=tot[member_rows], minlength=n_g)
        numer = np.bincount(kk % n_g, weights=kc, minlength=n_g)
        ratio = numer / np.maximum(denom, 1)
        for t in (0.3, 0.5, 0.7):
            pred = ratio >= t
            on = np.zeros(len(coords), bool); on[okv] = pred[vn[okv]]
            iou = (on & vert).sum() / max((on | vert).sum(), 1)
            pr = (on & vert).sum() / max(on.sum(), 1); rc = (on & vert).sum() / max(vert.sum(), 1)
            res.setdefault(("small" if o["small"] else "large", t), []).append((iou, pr, rc))
    print(scene, "votes", len(F), flush=True)
for (grp, t), v in sorted(res.items()):
    v = np.array(v)
    print(f"{grp} t={t}: n {len(v)} vertex P med {np.median(v[:,1]):.2f} R med {np.median(v[:,2]):.2f} IoU mean {v[:,0].mean():.3f} med {np.median(v[:,0]):.2f} >=0.5 {np.mean(v[:,0]>=.5):.2f} >=0.75 {np.mean(v[:,0]>=.75):.2f}")
