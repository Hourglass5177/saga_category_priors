"""Detection-first 3D instances: lift every 2D mask to Gaussians and merge masks across views.

Replaces "contrastive features + HDBSCAN on a 10k sample" (ledger 1.4: most ScanNet++ small objects
are never sampled) with the 2D detections themselves (ledger 1.9: SAM 3 finds 60 % of the visible
small objects on holdout).

lift  (GPU, cached per scene)
    ``--lift max``: every training view is rendered with the per-pixel strongest Gaussian
    (``render_with_max_contributor``, as in semantic voting); a mask becomes the set of Gaussians
    that are strongest at one or more of its pixels.
    ``--lift project``: the view's depth is rendered and every Gaussian whose centre projects onto
    the rendered surface (|z - depth| < ``--depth-tol`` + 1 % depth) counts as visible; a mask
    becomes all visible Gaussians whose centre falls inside it (thin and shell Gaussians that are
    never the strongest one get labelled too: GT-labelled Gaussians reach small mAP ~70 on holdout).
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
    6. With ``--base``: detection-first instances and the base pipeline's (which handles large
       objects well) are split by ``--route``. ``class``: the small-object classes (``SMALL_TARGETS``)
       from detection-first, every other class from the base. ``size``: by predicted size, as the
       metric bins GT, detection-first instances with a PCA-OBB diagonal <= ``--small-diag`` and
       base instances above it. Detection-first instances take the Gaussians they claim.
    7. ``--candidates-out``: every detection-first instance with its 3 best views (the member views
       showing most of its Gaussians) and its projected box, for ``tools/vlm_verify.py``.
       ``--verdicts``: the VLM answers per instance (free name, match with its class, count). An
       instance the VLM confirms keeps its class, one named as another small class is relabelled,
       any other is dropped, and one holding
       ``count`` >= 2 objects is split into ``count`` parts by k-means on the Gaussian centres.
    Output is the teacher prediction JSON (``finalize_prediction``), evaluated by eval_protocol.py.

Front-ends: ``--pred`` takes one or more open_vocab_2d.py roots (their masks are pooled per view);
``--gt-masks`` uses the ground-truth index maps of make_gt_object_masks.py instead (upper bound).

    python tools/detect_first_3d.py --pred <ovd2d>/S <ovd2d>/V --saga-root <run>/saga_root \
        --scenes s.json --cache <dir> --out <preds>/<arm> [--base <b0 preds>] [--verdicts <dir>]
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


def frame_masks(scene: str, image_name: str, args, gt) -> list | None:
    """(bool mask, name, score) of one view pooled over the ``--pred`` roots, or from the GT map."""
    from pycocotools import mask as rle

    if gt is not None:
        if image_name not in gt.files:
            return None
        index = gt[image_name]
        objects = json.loads(str(gt["objects"]))
        return [(index == k, objects[k]["class"], 1.0) for k in np.unique(index[index >= 0])]
    out, found = [], False
    for root in args.pred:
        path = root / scene / f"{image_name}.json"
        if path.is_file():
            found = True
            out += [(rle.decode(i["rle"]).astype(bool), i["name"], float(i["score"]))
                    for i in json.loads(path.read_text(encoding="utf-8"))["masks"]]
    return out if found else None


def lift_scene(scene: str, args, saga20: list[str]) -> Path:
    cache = args.cache / f"{scene}.npz"
    if cache.is_file():
        return cache
    import torch
    import torch.nn.functional as F

    from arguments import ModelParams, PipelineParams
    from category_priors.open_vocab_names import load_name_map, name_to_class
    from gaussian_renderer import render_with_depth, render_with_max_contributor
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
    xyz_h = torch.cat([gs.get_xyz.detach(), torch.ones(count, 1, device="cuda")], dim=1)
    observed = np.zeros(count, dtype=bool)
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    # names map through the benchmark's GT synonym table unless a run map is given
    from tools.scannetpp_saga20_gt import RAW_TO_SAGA

    name_map = load_name_map(args.name_map) if args.name_map else dict(RAW_TO_SAGA)
    mask_ids, mask_off, mask_cls, mask_score, mask_frame = [], [0], [], [], []
    vis_ids, vis_off, frames, proj = [], [0], [], []
    gt = np.load(args.gt_masks / f"{scene}.npz") if args.gt_masks else None
    size = None
    for camera in _load_cameras(run_args):
        items = frame_masks(scene, camera.image_name, args, gt)
        if items is None:
            continue
        with torch.no_grad():
            if args.lift == "max":
                render = render_with_max_contributor(camera, gs, run_args, bg)
                contributor = render["max_contributor"].detach().cpu().long()
                valid = (contributor >= 0) & (contributor < count) & (render["max_contribute"].detach().cpu() > 0)
                safe = contributor.clamp(0, count - 1)
                height, width = contributor.shape
                visible = np.unique(safe[valid].numpy()).astype(np.int32)
                pix_g = pix = None
            else:   # "project": every Gaussian whose centre lies on the rendered surface of the view
                depth = render_with_depth(camera, gs, run_args, bg)["depth"].detach().squeeze()
                height, width = depth.shape
                z = (xyz_h @ camera.world_view_transform)[:, 2]
                clip = xyz_h @ camera.full_proj_transform
                w = clip[:, 3].clamp(min=1e-6)
                col = torch.round(((clip[:, 0] / w + 1.0) * width - 1.0) * 0.5).long()
                row = torch.round(((clip[:, 1] / w + 1.0) * height - 1.0) * 0.5).long()
                inside = (clip[:, 3] > 1e-6) & (z > 0.05) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
                g = torch.nonzero(inside).squeeze(1)
                flat = row[g] * width + col[g]
                d = depth.reshape(-1)[flat]
                on = (d > 0) & ((z[g] - d).abs() < args.depth_tol + 0.01 * d)
                pix_g, pix = g[on].cpu().numpy().astype(np.int32), flat[on].cpu().numpy()
                visible = pix_g                       # each Gaussian once, ascending
        f = len(frames)
        frames.append(camera.image_name)
        proj.append(camera.full_proj_transform.detach().cpu().double().numpy())
        size = (width, height)
        observed[visible] = True
        vis_ids.append(visible)
        vis_off.append(vis_off[-1] + len(visible))
        for mask, name, mask_sc in items:
            cls = name_to_class(name, name_map)
            if cls is None or cls not in saga20:
                continue
            m = torch.from_numpy(mask.astype(np.float32))
            if m.shape != (height, width):
                m = F.interpolate(m[None, None], size=(height, width), mode="area")[0, 0]
            if pix_g is None:
                ids = np.unique(safe[(m >= 0.5) & valid].numpy()).astype(np.int32)
            else:
                ids = pix_g[(m >= 0.5).reshape(-1).numpy()[pix]]
            if len(ids) == 0:
                continue
            mask_ids.append(ids)
            mask_off.append(mask_off[-1] + len(ids))
            mask_cls.append(saga20.index(cls))
            mask_score.append(mask_sc)
            mask_frame.append(f)
    xyz = gs.get_xyz.detach().cpu().numpy()
    scales = gs.get_scaling.detach().cpu().max(dim=-1).values
    big = (scales > scales.median() * 0.8).numpy()           # postprocess --scale_threshold 0.8
    transparent = (gs.get_opacity.detach().cpu().squeeze() < 0.005).numpy()
    if args.lift == "project" and mask_ids:
        # visibility is only needed for Gaussians inside some mask (the merge's "seen" counts);
        # ``observed`` keeps the full any-view flag for the hidden-Gaussian spread
        in_mask = np.unique(np.concatenate(mask_ids))
        vis_ids = [v[np.isin(v, in_mask, assume_unique=True)] for v in vis_ids]
        vis_off = np.concatenate([[0], np.cumsum([len(v) for v in vis_ids])])
    args.cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, xyz=xyz.astype(np.float32), big=big, transparent=transparent, observed=observed,
                        mask_ids=np.concatenate(mask_ids) if mask_ids else np.zeros(0, np.int32),
                        mask_off=np.asarray(mask_off), mask_cls=np.asarray(mask_cls),
                        mask_score=np.asarray(mask_score), mask_frame=np.asarray(mask_frame),
                        vis_ids=np.concatenate(vis_ids), vis_off=np.asarray(vis_off),
                        frames=np.asarray(frames), proj=np.asarray(proj), size=np.asarray(size))
    print(f"{scene}: lifted {len(mask_cls)} masks over {len(frames)} views", flush=True)
    return cache


def candidate_views(gauss, frames_of, d, vis_rows, k: int = 3) -> list[dict]:
    """The k member views showing most of the instance, with its projected box (0..1 of the image)."""
    W, H = (int(v) for v in d["size"])
    shown = [np.isin(gauss, vis_rows[f]) for f in frames_of]
    out = []
    for i in np.argsort([-s.sum() for s in shown])[:k]:
        g = gauss[shown[i]]
        if len(g) == 0:
            continue
        clip = np.hstack([d["xyz"][g], np.ones((len(g), 1))]) @ d["proj"][frames_of[i]]
        w = np.maximum(clip[:, 3], 1e-6)
        px = ((clip[:, 0] / w + 1.0) * W - 1.0) * 0.5
        py = ((clip[:, 1] / w + 1.0) * H - 1.0) * 0.5
        x0, x1 = np.percentile(px, [2, 98])
        y0, y1 = np.percentile(py, [2, 98])
        box = [max(x0, 0) / W, max(y0, 0) / H, min(x1, W - 1) / W, min(y1, H - 1) / H]
        if box[2] > box[0] and box[3] > box[1]:
            out.append({"frame": str(d["frames"][frames_of[i]]), "box": [round(float(v), 4) for v in box]})
    return out


def apply_verdicts(instances, verdicts, xyz, class_names, small_ids, args):
    """Relabel / drop / split detection-first instances by the VLM answers (keyed by instance id)."""
    from scipy.cluster.vq import kmeans2

    out = []
    for i, (gauss, c, s, ratio, frames_of) in enumerate(instances):
        v = verdicts.get(str(i))
        if v is None:                                   # no usable view: keep as is
            out.append((gauss, c, s, ratio, frames_of))
            continue
        if v["n"] != len(gauss) or v["class_in"] != class_names[c]:
            raise ValueError("verdicts do not match these instances (different merge settings?)")
        new = v["class_in"] if v.get("match") else v["class"]
        if new is None or new not in class_names or class_names.index(new) not in small_ids:
            continue                                    # not a small-object class: drop
        c = class_names.index(new)
        k = min(int(v["count"]), args.max_split, len(gauss) // args.min_gaussians)
        if k < 2:
            out.append((gauss, c, s, ratio, frames_of))
            continue
        _, part = kmeans2(xyz[gauss].astype(np.float64), k, seed=0, minit="++")
        for j in range(k):
            sel = part == j
            if sel.sum() >= args.min_gaussians:
                out.append((gauss[sel], c, s, ratio[sel], frames_of))
    return out


def merge_scene(cache: Path, args, saga20: list[str], base: dict | None = None, scene: str = "") -> dict:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    from category_priors.prediction_finalization import (finalize_prediction, prediction_output_payload)

    d = np.load(cache)
    xyz, n_g = d["xyz"], len(d["xyz"])
    off, ids_all = d["mask_off"], d["mask_ids"]
    cls, score, frame = d["mask_cls"], d["mask_score"], d["mask_frame"]
    n_frames = len(d["frames"])
    vis_off = d["vis_off"]
    vis = csr_matrix((np.ones(len(d["vis_ids"]), np.float32), d["vis_ids"], vis_off),
                     shape=(n_frames, n_g)).tocsc()            # column slices per instance
    instances = []                                   # (gaussian ids, class, score, ratio, views)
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
            instances.append((gauss, int(c), s, ratio, member_frames))
    from category_priors.open_vocab_names import SMALL_TARGETS

    small_ids = {saga20.index(c) for c in SMALL_TARGETS if c in saga20}

    def diag(gauss):
        from category_priors.evaluator import obb_diagonal

        core = gauss[~d["big"][gauss]]
        return obb_diagonal(xyz[core if len(core) >= 3 else gauss])

    if base is not None and args.route == "class":
        instances = [t for t in instances if t[1] in small_ids]
    elif base is not None:
        instances = [t for t in instances if diag(t[0]) <= args.small_diag]
    if args.candidates_out is not None:
        vis_rows = [d["vis_ids"][vis_off[f]:vis_off[f + 1]] for f in range(n_frames)]
        rows = [{"id": i, "class": saga20[t[1]], "n": int(len(t[0])), "score": round(t[2], 4),
                 "views": candidate_views(t[0], t[4], d, vis_rows)} for i, t in enumerate(instances)]
        args.candidates_out.mkdir(parents=True, exist_ok=True)
        (args.candidates_out / f"{scene}.json").write_text(json.dumps({"scene": scene, "instances": rows}))
        np.savez_compressed(args.candidates_out / f"{scene}.members.npz",
                            **{str(i): t[0] for i, t in enumerate(instances)})
    if args.verdicts is not None:
        verdicts = json.loads((args.verdicts / f"{scene}.json").read_text(encoding="utf-8"))
        before = len(instances)
        instances = apply_verdicts(instances, verdicts, xyz, saga20, small_ids, args)
        print(f"{scene}: verdicts {before} -> {len(instances)} instances", flush=True)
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
    for raw, (gauss, c, s, _, _) in enumerate(instances):
        if too_few[raw]:
            continue
        row = np.zeros(len(class_names))
        row[c] = s
        ratios[raw] = row
    # Gaussians never strongest in any view (interior / occluded) take the label of the nearest
    # observed Gaussian within ``--spread`` m (instance or background), as the vote candidates do
    observed = d["observed"] if "observed" in d.files else np.asarray(vis.sum(0)).ravel() > 0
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
            if args.route == "class" and class_names.index(inst["class"]) in small_ids:
                continue
            if args.route == "size":
                own = np.nonzero(base_labels == int(key))[0]
                if len(own) < 3 or diag(own) <= args.small_diag:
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
    parser.add_argument("--pred", type=Path, nargs="+", default=[], help="open_vocab_2d.py output roots (pooled)")
    parser.add_argument("--gt-masks", type=Path, default=None, help="make_gt_object_masks.py dir (upper bound)")
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="prediction root (<out>/<scene>/output.json)")
    parser.add_argument("--name-map", type=Path, default=None)
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--lift", choices=("max", "project"), default="max",
                        help="max: strongest Gaussian per pixel; project: Gaussians on the rendered surface")
    parser.add_argument("--depth-tol", type=float, default=0.03, help="project: |z - depth| < tol + 1%% depth (m)")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--consistency", action="store_true")
    parser.add_argument("--min-gaussians", type=int, default=3)
    parser.add_argument("--spread", type=float, default=0.05)
    parser.add_argument("--assign", choices=("ratio", "smallest"), default="ratio")
    parser.add_argument("--base", type=Path, default=None,
                        help="base pipeline predictions: keep their non-small classes, small classes from here")
    parser.add_argument("--route", choices=("class", "size"), default="class")
    parser.add_argument("--small-diag", type=float, default=0.886, help="size route: PCA-OBB diagonal (m), as the metric")
    parser.add_argument("--candidates-out", type=Path, default=None, help="write VLM candidates per scene")
    parser.add_argument("--verdicts", type=Path, default=None, help="vlm_verify.py answers per scene")
    parser.add_argument("--max-split", type=int, default=12)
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
        payload = merge_scene(cache, args, saga20, base, scene)
        write_prediction_output_atomic(args.out / scene / "output.json", payload)
        print(f"{scene}: {len(payload['instances'])} instances", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
