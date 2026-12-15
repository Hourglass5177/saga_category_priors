"""Detection-first 3D instances: lift every 2D mask to Gaussians and merge masks across views.

Replaces "contrastive features + HDBSCAN on a 10k sample" (ledger 1.4: most ScanNet++ small objects
are never sampled) with the 2D detections themselves (ledger 1.9: SAM 3 finds 60 % of the visible
small objects on holdout).

lift  (GPU, cached per scene)
    Every training view is rendered with the per-pixel strongest Gaussian
    (``render_with_max_contributor``, as in semantic voting). A mask becomes the set of Gaussians
    that are strongest at one or more of its pixels; the visible Gaussians of each view are kept too.
merge (CPU, from the cache)
    1. Masks of one SAGA20 class are linked when their Gaussian sets overlap,
       |A n B| / min(|A|, |B|) >= ``--overlap``; connected masks form one instance.
    2. A Gaussian belongs to an instance when it is inside the instance's masks in at least half of
       the instance's views in which it is visible.
    3. Score = mean mask score, times (with ``--consistency``) the share of views showing the
       instance (>= 30 % of its Gaussians visible) in which it was detected.
    4. Gaussians claimed by several instances go to the one whose masks cover them in the largest
       share of their views (``--assign ratio``; ties to the smaller instance), or simply to the
       smallest instance (``--assign smallest``).
    5. Gaussians never strongest in any view take the label of the nearest observed Gaussian
       within ``--spread`` m (5 cm, the evaluation radius).
    6. With ``--base``: the base pipeline's instances are kept (it handles large objects well) and
       only detection-first instances with a small PCA-OBB diagonal (``--small-diag``, the metric's
       threshold) are added on top, taking the Gaussians they claim.
    Output is the teacher prediction JSON (``finalize_prediction``), evaluated by eval_protocol.py.

    python tools/detect_first_3d.py --pred <ovd2d>/S --saga-root <run>/saga_root --scenes s.json \
        --cache <dir> --out <preds>/<arm> [--overlap 0.5] [--consistency]
"""
from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def lift_scene(scene: str, args, saga20: list[str]) -> Path:
    cache = args.cache / f"{scene}.npz"
    if cache.is_file():
        return cache
    import torch
    import torch.nn.functional as F
    from pycocotools import mask as rle

    from arguments import ModelParams, PipelineParams
    from category_priors.open_vocab_names import load_name_map, name_to_class
    from gaussian_renderer import render_with_max_contributor
    from postprocess import _load_cameras
    from scene.gaussian_model import GaussianModel

    base = args.saga_root / scene
    parser = ArgumentParser()
    ModelParams(parser), PipelineParams(parser)
    run_args = parser.parse_args(["--sh_degree", str(args.sh_degree),
                                  "--images_path", str(base / "fastRecon/dense/sparse/0/images"),
                                  "--sparse_path", str(base / "fastRecon/dense/sparse/0"),
                                  "--point_cloud_path", str(base / PLY)])
    gs = GaussianModel(args.sh_degree)
    gs.load_ply(run_args.point_cloud_path)
    count = len(gs.get_xyz)
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    name_map = load_name_map(args.name_map)
    mask_ids, mask_off, mask_cls, mask_score, mask_frame = [], [0], [], [], []
    vis_ids, vis_off, frames = [], [0], []
    for camera in _load_cameras(run_args):
        path = args.pred / scene / f"{camera.image_name}.json"
        if not path.is_file():
            continue
        with torch.no_grad():
            render = render_with_max_contributor(camera, gs, run_args, bg)
        contributor = render["max_contributor"].detach().cpu().long()
        valid = (contributor >= 0) & (contributor < count) & (render["max_contribute"].detach().cpu() > 0)
        safe = contributor.clamp(0, count - 1)
        height, width = contributor.shape
        f = len(frames)
        frames.append(camera.image_name)
        visible = np.unique(safe[valid].numpy()).astype(np.int32)
        vis_ids.append(visible)
        vis_off.append(vis_off[-1] + len(visible))
        for item in json.loads(path.read_text(encoding="utf-8"))["masks"]:
            cls = name_to_class(item["name"], name_map)
            if cls is None or cls not in saga20:
                continue
            m = torch.from_numpy(rle.decode(item["rle"]).astype(np.float32))
            if m.shape != (height, width):
                m = F.interpolate(m[None, None], size=(height, width), mode="area")[0, 0]
            ids = np.unique(safe[(m >= 0.5) & valid].numpy()).astype(np.int32)
            if len(ids) == 0:
                continue
            mask_ids.append(ids)
            mask_off.append(mask_off[-1] + len(ids))
            mask_cls.append(saga20.index(cls))
            mask_score.append(float(item["score"]))
            mask_frame.append(f)
    xyz = gs.get_xyz.detach().cpu().numpy()
    scales = gs.get_scaling.detach().cpu().max(dim=-1).values
    big = (scales > scales.median() * 0.8).numpy()           # postprocess --scale_threshold 0.8
    transparent = (gs.get_opacity.detach().cpu().squeeze() < 0.005).numpy()
    args.cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, xyz=xyz.astype(np.float32), big=big, transparent=transparent,
                        mask_ids=np.concatenate(mask_ids) if mask_ids else np.zeros(0, np.int32),
                        mask_off=np.asarray(mask_off), mask_cls=np.asarray(mask_cls),
                        mask_score=np.asarray(mask_score), mask_frame=np.asarray(mask_frame),
                        vis_ids=np.concatenate(vis_ids), vis_off=np.asarray(vis_off),
                        frames=np.asarray(frames))
    print(f"{scene}: lifted {len(mask_cls)} masks over {len(frames)} views", flush=True)
    return cache


def merge_scene(cache: Path, args, saga20: list[str], base: dict | None = None) -> dict:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    from category_priors.prediction_finalization import (finalize_prediction, prediction_output_payload)

    d = np.load(cache)
    xyz, n_g = d["xyz"], len(d["xyz"])
    off, ids_all = d["mask_off"], d["mask_ids"]
    cls, score, frame = d["mask_cls"], d["mask_score"], d["mask_frame"]
    n_frames = len(d["frames"])
    vis = csr_matrix((np.ones(len(d["vis_ids"]), np.float32), d["vis_ids"], d["vis_off"]),
                     shape=(n_frames, n_g)).tocsc()            # column slices per instance
    instances = []                                   # (gaussian ids, class, score)
    for c in np.unique(cls):
        sel = np.nonzero(cls == c)[0]
        rows = [ids_all[off[i]:off[i + 1]] for i in sel]
        lengths = np.asarray([len(r) for r in rows])
        M = csr_matrix((np.ones(lengths.sum(), np.float32), np.concatenate(rows),
                        np.concatenate([[0], np.cumsum(lengths)])), shape=(len(sel), n_g))
        inter = (M @ M.T).tocoo()
        smaller = np.minimum(lengths[inter.row], lengths[inter.col])
        keep = inter.data / smaller >= args.overlap
        graph = csr_matrix((np.ones(keep.sum()), (inter.row[keep], inter.col[keep])), shape=(len(sel),) * 2)
        n_comp, comp = connected_components(graph, directed=False)
        for k in range(n_comp):
            members = np.nonzero(comp == k)[0]
            cand, hits = np.unique(M[members].indices, return_counts=True)
            member_frames = np.unique(frame[sel[members]])
            seen = np.asarray(vis[:, cand][member_frames].sum(0)).ravel()
            ratio = hits / np.maximum(seen, 1)
            keep_g = ratio >= 0.5
            gauss, ratio = cand[keep_g], ratio[keep_g]
            if len(gauss) < args.min_gaussians:
                continue
            s = float(score[sel[members]].mean())
            if args.consistency:
                shown = np.asarray(vis[:, gauss].sum(1)).ravel() >= 0.3 * len(gauss)
                s *= min(1.0, len(member_frames) / max(int(shown.sum()), 1))
            instances.append((gauss, int(c), s, ratio))
    if base is not None:                             # small-object branch only
        from category_priors.evaluator import obb_diagonal

        instances = [t for t in instances
                     if obb_diagonal(xyz[t[0][~d["big"][t[0]]]] if (~d["big"][t[0]]).sum() >= 3 else xyz[t[0]])
                     <= args.small_diag]
    labels = np.full(n_g, -1, dtype=np.int64)
    class_names = list(saga20)
    ratios = {}
    order = sorted(range(len(instances)), key=lambda i: len(instances[i][0]))
    if args.assign == "smallest":
        for raw in order:
            gauss = instances[raw][0]
            labels[gauss[labels[gauss] < 0]] = raw
    else:   # "ratio": a Gaussian goes to the instance whose masks cover it most consistently
        if instances:
            g_all = np.concatenate([instances[i][0] for i in order])
            r_all = np.concatenate([instances[i][3] for i in order])
            i_all = np.concatenate([np.full(len(instances[i][0]), i) for i in order])
            rank = np.concatenate([np.full(len(instances[i][0]), k) for k, i in enumerate(order)])
            pick = np.lexsort((rank, -r_all, g_all))           # per Gaussian: highest ratio, then smaller
            first = np.ones(len(pick), bool)
            first[1:] = g_all[pick][1:] != g_all[pick][:-1]
            labels[g_all[pick][first]] = i_all[pick][first]
    counts = np.bincount(labels[labels >= 0], minlength=len(instances))
    too_few = counts < args.min_gaussians
    labels[(labels >= 0) & too_few[np.maximum(labels, 0)]] = -1
    for raw, (gauss, c, s, _) in enumerate(instances):
        if too_few[raw]:
            continue
        row = np.zeros(len(class_names))
        row[c] = s
        ratios[raw] = row
    # Gaussians never strongest in any view (interior / occluded) take the label of the nearest
    # observed Gaussian within ``--spread`` m (instance or background), as the vote candidates do
    observed = np.asarray(vis.sum(0)).ravel() > 0
    if args.spread > 0 and observed.any():
        from scipy.spatial import cKDTree

        obs, hidden = np.nonzero(observed)[0], np.nonzero(~observed)[0]
        dist, near = cKDTree(xyz[obs]).query(xyz[hidden], k=1, distance_upper_bound=args.spread, workers=-1)
        ok = np.isfinite(dist)
        labels[hidden[ok]] = labels[obs[near[ok]]]
    if base is not None:
        # base pipeline instances keep every Gaussian the small branch does not claim
        base_labels = np.asarray(base["point_labels"], dtype=np.int64)
        if len(base_labels) != n_g:
            raise ValueError("base prediction and Gaussian model differ in point count")
        offset = len(ratios) and max(ratios) + 1
        merged = np.full(n_g, -1, dtype=np.int64)
        for key, inst in base["instances"].items():
            if inst["class"] not in class_names:
                continue
            raw = offset + int(key)
            merged[base_labels == int(key)] = raw
            row = np.zeros(len(class_names))
            row[class_names.index(inst["class"])] = float(inst["score"])
            ratios[raw] = row
        merged[labels >= 0] = labels[labels >= 0]
        labels = merged
    finalized = finalize_prediction(point_labels=labels, xyz_scene=xyz, is_big_gaussian=d["big"],
                                    vote_ratios_by_raw=ratios, class_names=class_names,
                                    selected_classes=class_names, label_threshold=0.0)
    return prediction_output_payload(finalized, is_big_gaussian=d["big"], is_transparent_gaussian=d["transparent"])


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="open_vocab_2d.py output root")
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="prediction root (<out>/<scene>/output.json)")
    parser.add_argument("--name-map", type=Path, default=None)
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--consistency", action="store_true")
    parser.add_argument("--min-gaussians", type=int, default=3)
    parser.add_argument("--spread", type=float, default=0.05)
    parser.add_argument("--assign", choices=("ratio", "smallest"), default="ratio")
    parser.add_argument("--base", type=Path, default=None,
                        help="base pipeline predictions: keep them, add only small detection-first instances")
    parser.add_argument("--small-diag", type=float, default=0.886, help="small = PCA-OBB diagonal (m), as the metric")
    args = parser.parse_args()

    from category_priors.prediction_finalization import write_prediction_output_atomic
    from category_priors.taxonomy import load_taxonomy

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    for scene in json.loads(args.scenes.read_text())["scenes"]:
        cache = lift_scene(scene, args, saga20)
        if args.out is None:
            continue
        base = None
        if args.base is not None:
            base = json.loads((args.base / scene / "output.json").read_text(encoding="utf-8"))
        payload = merge_scene(cache, args, saga20, base)
        write_prediction_output_atomic(args.out / scene / "output.json", payload)
        print(f"{scene}: {len(payload['instances'])} instances", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
