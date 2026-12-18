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
        return [(index == k, objects[k]["class"], 1.0, int(k)) for k in np.unique(index[index >= 0])]
    out, found = [], False
    for root in args.pred:
        path = root / scene / f"{image_name}.json"
        if path.is_file():
            found = True
            out += [(rle.decode(i["rle"]).astype(bool), i["name"], float(i["score"]), -1)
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
    from gaussian_renderer import render, render_with_depth, render_with_max_contributor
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
    mask_ids, mask_off, mask_cls, mask_score, mask_frame, mask_obj, mask_w = [], [0], [], [], [], [], []
    vis_ids, vis_off, vis_w, frames, proj = [], [0], [], [], []
    gt = np.load(args.gt_masks / f"{scene}.npz") if args.gt_masks else None
    oracle = np.load(args.oracle_match / f"{scene}.npz") if args.oracle_match else None
    unmatched = -2
    size = None
    for camera in _load_cameras(run_args):
        items = frame_masks(scene, camera.image_name, args, gt)
        if items is None:
            continue
        weight_of = None
        if args.lift == "weighted":
            # every Gaussian's alpha * transmittance summed over the pixels of a mask, read off the
            # rasterizer's backward pass: d(sum(render * mask)) / d(colour) = sum_p alpha T
            ones = torch.ones(count, 3, device="cuda", requires_grad=True)
            image = render(camera, gs, run_args, bg, override_color=ones)["render"]
            height, width = image.shape[1:]

            def weight_of(stack):                    # (k <= 3, H, W) -> (count, k)
                grad = torch.zeros_like(image)
                grad[:len(stack)] = stack
                return torch.autograd.grad(image, ones, grad_outputs=grad, retain_graph=True)[0][:, :len(stack)]

            total = weight_of(torch.ones(1, height, width, device="cuda"))[:, 0]
            keep = torch.nonzero(total > args.min_weight).squeeze(1)
            visible = keep.cpu().numpy().astype(np.int32)
            total_vis = total[keep].detach().cpu().numpy().astype(np.float32)
            pix_g = pix = None
        with torch.no_grad():
            if args.lift == "weighted":
                pass
            elif args.lift == "max":
                out = render_with_max_contributor(camera, gs, run_args, bg)
                contributor = out["max_contributor"].detach().cpu().long()
                valid = (contributor >= 0) & (contributor < count) & (out["max_contribute"].detach().cpu() > 0)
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
        if weight_of is not None:
            vis_w.append(total_vis)
        kept = []
        for mask, name, mask_sc, obj in items:
            cls = name_to_class(name, name_map)
            if cls is None or cls not in saga20:
                continue
            m = torch.from_numpy(mask.astype(np.float32))
            if m.shape != (height, width):
                m = F.interpolate(m[None, None], size=(height, width), mode="area")[0, 0]
            m = m >= 0.5
            if oracle is not None:      # diagnosis: the GT object this predicted mask covers (IoU >= 0.5)
                obj, index = unmatched, oracle[camera.image_name] if camera.image_name in oracle.files else None
                if index is not None and m.any():
                    ids_gt, inter = np.unique(index[m.numpy()], return_counts=True)
                    for k, n_in in zip(ids_gt, inter):
                        if k >= 0 and n_in / (m.sum().item() + (index == k).sum() - n_in) >= 0.5:
                            obj = int(k)
                if obj == unmatched:
                    unmatched -= 1
            kept.append((m, cls, mask_sc, obj))
        for start in range(0, len(kept), 3):
            group = kept[start:start + 3]
            if weight_of is not None:
                w = weight_of(torch.stack([g[0] for g in group]).float().cuda()).detach()
            for k, (m, cls, mask_sc, obj) in enumerate(group):
                if weight_of is not None:
                    sel = torch.nonzero(w[:, k] > args.min_weight).squeeze(1)
                    ids = sel.cpu().numpy().astype(np.int32)
                    mask_w.append(w[sel, k].cpu().numpy().astype(np.float32))
                elif pix_g is None:
                    ids = np.unique(safe[m & valid].numpy()).astype(np.int32)
                else:
                    ids = pix_g[m.reshape(-1).numpy()[pix]]
                if len(ids) == 0:
                    if weight_of is not None:
                        mask_w.pop()
                    continue
                mask_ids.append(ids)
                mask_off.append(mask_off[-1] + len(ids))
                mask_cls.append(saga20.index(cls))
                mask_score.append(mask_sc)
                mask_frame.append(f)
                mask_obj.append(obj)
    xyz = gs.get_xyz.detach().cpu().numpy()
    scales = gs.get_scaling.detach().cpu().max(dim=-1).values
    big = (scales > scales.median() * 0.8).numpy()           # postprocess --scale_threshold 0.8
    transparent = (gs.get_opacity.detach().cpu().squeeze() < 0.005).numpy()
    extra = {}
    if args.lift in ("project", "weighted") and mask_ids:
        # visibility is only needed for Gaussians inside some mask (the merge's "seen" counts);
        # ``observed`` keeps the full any-view flag for the hidden-Gaussian spread
        in_mask = np.unique(np.concatenate(mask_ids))
        keep_v = [np.isin(v, in_mask, assume_unique=True) for v in vis_ids]
        vis_ids = [v[k] for v, k in zip(vis_ids, keep_v)]
        if vis_w:
            extra["vis_w"] = np.concatenate([v[k] for v, k in zip(vis_w, keep_v)])
        vis_off = np.concatenate([[0], np.cumsum([len(v) for v in vis_ids])])
    if mask_w:
        extra["mask_w"] = np.concatenate(mask_w)
    args.cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, xyz=xyz.astype(np.float32), big=big, transparent=transparent, observed=observed,
                        mask_ids=np.concatenate(mask_ids) if mask_ids else np.zeros(0, np.int32),
                        mask_off=np.asarray(mask_off), mask_cls=np.asarray(mask_cls),
                        mask_score=np.asarray(mask_score), mask_frame=np.asarray(mask_frame),
                        vis_ids=np.concatenate(vis_ids), vis_off=np.asarray(vis_off),
                        frames=np.asarray(frames), proj=np.asarray(proj), size=np.asarray(size),
                        mask_obj=np.asarray(mask_obj, dtype=np.int64), **extra)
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


def too_big(prior, class_name: str, points: np.ndarray) -> bool:
    """Class size prior (range gate, upper side only): some extent > tau x the class mean."""
    if prior is None or class_name not in prior.table or len(points) < 4:
        return False
    from category_priors.size_prior import robust_extents

    logs = np.log(np.maximum(robust_extents(points.astype(np.float64)), 1e-4))
    return bool(np.any(logs - prior.table[class_name][0] > np.log(prior.tau)))


def consensus_groups(M, mask_frame, n_frames: int, xyz, class_name: str, prior, args) -> list[np.ndarray]:
    """MaskClustering's view-consensus clustering (Yan et al. 2024, ``graph/construction.py`` and
    ``iterative_clustering.py``) on the Gaussians of one class's masks, plus a class size gate.

    In a view, a mask is visible when >= 30 % of its Gaussians (or >= 500) fall in some mask there,
    and contained by the mask holding > 80 % of those, else split; masks split in > 30 % of their
    visible views are under-segmented (e.g. a row of books), dropped, and their containment undone.
    Nodes merge when, among the views where both are contained, >= ``--consensus`` contain them in
    one mask, with the observer threshold lowered over the 95..0 percentiles. A merge whose
    Gaussians exceed the class size prior (``--size-prior``) is refused.
    """
    from scipy.sparse import csr_matrix

    n = M.shape[0]
    size = np.asarray(M.sum(1)).ravel()
    of_frame = csr_matrix((np.ones(n, np.float32), (np.arange(n), mask_frame)), shape=(n, n_frames))
    cover = (of_frame.T @ M).tocsr()
    cover.data[:] = 1                                                  # (views, Gaussians) in some mask
    covered = (M @ cover.T).toarray()                                  # (masks, views)
    inter = (M @ M.T).tocoo()
    fr = mask_frame[inter.col]
    order = np.lexsort((-inter.data, fr, inter.row))
    r, f, j, v = inter.row[order], fr[order], inter.col[order], inter.data[order]
    first = np.ones(len(r), bool)
    first[1:] = (r[1:] != r[:-1]) | (f[1:] != f[:-1])
    r, f, j, v = r[first], f[first], j[first], v[first]                # best mask per (mask, view)
    c = covered[r, f]
    visible = (c / np.maximum(size[r], 1) >= 0.3) | (c >= 500)
    contained = visible & (v / np.maximum(c, 1) > 0.8)
    split = np.bincount(r[visible & ~contained], minlength=n)
    n_visible = np.bincount(r[visible], minlength=n)
    under = (n_visible == 0) | (split > 0.3 * n_visible)
    r, f, j = r[contained], f[contained], j[contained]
    undo = under[j]                                                    # under-segmented holders
    r, f, j = r[~undo], f[~undo], j[~undo]
    vf = csr_matrix((np.ones(len(r), np.float32), (r, f)), shape=(n, n_frames))
    cm = csr_matrix((np.ones(len(r), np.float32), (r, j)), shape=(n, n))
    vf.data[:] = 1
    cm.data[:] = 1
    positive = (vf @ vf.T).data
    thresholds = []
    for pct in range(95, -5, -5):
        t = np.percentile(positive, pct) if len(positive) else 1
        if t <= 1:
            if pct < 50:
                break
            t = 1
        thresholds.append(t)
    keep = np.nonzero(~under)[0]
    if not len(keep):
        return []
    nodes = [np.array([i]) for i in keep]
    vf, cm = vf[keep], cm[keep]
    pts = [M[i].indices for i in keep]
    for t in thresholds:
        support = (cm @ cm.T).tocoo()
        a, b = support.row, support.col
        upper = a < b
        a, b, sup = a[upper], b[upper], support.data[upper]
        if not len(a):
            break
        observer = np.asarray((vf[a].multiply(vf[b])).sum(1)).ravel()
        rate = sup / (observer + 1e-7)
        ok = (rate >= args.consensus) & (observer >= t)
        a, b, rate = a[ok], b[ok], rate[ok]
        parent = np.arange(len(nodes))

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        members = {i: pts[i] for i in range(len(nodes))}
        for e in np.argsort(-rate, kind="stable"):
            ra, rb = root(a[e]), root(b[e])
            if ra == rb:
                continue
            union = np.union1d(members[ra], members[rb])
            if too_big(prior, class_name, xyz[union]):
                continue
            parent[rb] = ra
            members[ra] = union
        roots = np.asarray([root(i) for i in range(len(nodes))])
        uniq, new_id = np.unique(roots, return_inverse=True)
        agg = csr_matrix((np.ones(len(nodes), np.float32), (new_id, np.arange(len(nodes)))), shape=(len(uniq), len(nodes)))
        vf, cm = (agg @ vf).tocsr(), (agg @ cm).tocsr()
        vf.data[:] = 1
        cm.data[:] = 1
        nodes = [np.concatenate([nodes[i] for i in np.nonzero(new_id == k)[0]]) for k in range(len(uniq))]
        pts = [members[q] for q in uniq]
    return nodes


def cut_allowed(instances, xyz, big, saga20, args, scene) -> np.ndarray:
    """Which detection-first instances may take Gaussians from a protected large base instance.

    none: nobody (= --protect-large); all: everybody (= no protection for them);
    prior: the instance's robust extents pass the class size prior (``--cut-mode`` class /
    shuffle / agnostic as controls); oracle (diagnosis only): best same-class GT IoU >= 0.5 on
    the evaluator's vertex mapping (nearest Gaussian within 5 cm).
    """
    allowed = np.zeros(max(len(instances), 1), bool)
    if args.cut == "all":
        allowed[:] = True
    elif args.cut == "prior":
        from category_priors.size_prior import PriorTable, robust_extents

        table = PriorTable(args.cut_prior, tuple(saga20), mode=args.cut_mode, seed=args.cut_seed,
                           gate=args.cut_gate, tau=args.cut_tau)
        for i, (gauss, c, *_rest) in enumerate(instances):
            if saga20[c] not in table.table:
                continue                               # no prior for this class: stays protected
            core = gauss[~big[gauss]]
            w, _ = table.weight(saga20[c], robust_extents(xyz[core if len(core) >= 4 else gauss]))
            allowed[i] = w >= 0.5
    elif args.cut == "oracle":
        from scipy.spatial import cKDTree

        from category_priors.evaluator import _all_ground_truth_instances, load_ground_truth_npz

        coords, gt = load_ground_truth_npz(args.cut_gt / f"{scene}.npz", scene)
        dist, near = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
        ok = np.isfinite(dist)
        for i, (gauss, c, *_rest) in enumerate(instances):
            member = np.zeros(len(xyz), bool)
            member[gauss] = True
            pred = np.zeros(len(coords), bool)
            pred[ok] = member[near[ok]]
            best = 0.0
            for mask in _all_ground_truth_instances(gt, c):
                inter = np.count_nonzero(mask & pred)
                if inter:
                    best = max(best, inter / np.count_nonzero(mask | pred))
            allowed[i] = best >= 0.5
    if args.cut != "none":
        print(f"{scene}: cut allowed {int(allowed[:len(instances)].sum())}/{len(instances)}", flush=True)
    return allowed


def instance_candidates(d, args, saga20: list[str]) -> tuple[list[tuple], object]:
    """Merge steps 1–2 before the membership cut: masks of one class are linked into instances, and
    every Gaussian in any of an instance's masks gets its vote ratio (views where it is inside the
    instance's masks / the instance's views in which it is visible).

    Returns ``[(cand, ratio, class, mask rows, member views), ...]`` and the binary visibility matrix.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    xyz, n_g = d["xyz"], len(d["xyz"])
    off, ids_all = d["mask_off"], d["mask_ids"]
    cls, score, frame = d["mask_cls"], d["mask_score"], d["mask_frame"]
    n_frames = len(d["frames"])
    vis_off = d["vis_off"]
    weighted = "mask_w" in d.files
    w_all = d["mask_w"] if weighted else np.ones(len(ids_all), np.float32)
    vis_w = d["vis_w"] if "vis_w" in d.files else np.ones(len(d["vis_ids"]), np.float32)
    vis = csr_matrix((vis_w, d["vis_ids"], vis_off), shape=(n_frames, n_g))
    vis_bin = csr_matrix((np.ones(len(vis_w), np.float32), d["vis_ids"], vis_off), shape=(n_frames, n_g))
    vis_csc = vis.tocsc()                             # column slices per instance
    # per-view membership probability of every mask entry: its weight inside the mask over the
    # Gaussian's whole weight in that view (1 for the max / project lifts)
    entry_frame = np.repeat(frame, np.diff(off)).astype(np.int64)
    vis_key = np.repeat(np.arange(n_frames, dtype=np.int64), np.diff(vis_off)) * n_g + d["vis_ids"]
    at = np.searchsorted(vis_key, entry_frame * n_g + ids_all)
    at = np.minimum(at, len(vis_w) - 1)
    prob = np.where(vis_key[at] == entry_frame * n_g + ids_all, w_all / np.maximum(vis_w[at], 1e-12), 1.0)
    prior = None
    if args.size_prior is not None:
        from category_priors.size_prior import PriorTable

        prior = PriorTable(args.size_prior, tuple(saga20), mode="class", seed=0, gate="range", tau=args.prior_tau)
    out = []
    for c in np.unique(cls):
        sel = np.nonzero(cls == c)[0]
        rows = [np.arange(off[i], off[i + 1]) for i in sel]
        core = [r[prob[r] >= 0.5] for r in rows]     # the Gaussians each mask holds in its view
        lengths = np.asarray([len(r) for r in core])
        M = csr_matrix((np.ones(lengths.sum(), np.float32), ids_all[np.concatenate(core)],
                        np.concatenate([[0], np.cumsum(lengths)])), shape=(len(sel), n_g))
        if args.group == "gt":
            comp = np.unique(d["mask_obj"][sel], return_inverse=True)[1]
            groups = [np.nonzero(comp == k)[0] for k in range(comp.max() + 1)]
        elif args.link == "consensus":
            groups = consensus_groups(M, frame[sel], n_frames, xyz, saga20[c], prior, args)
        else:
            inter = (M @ M.T).tocoo()
            smaller = np.maximum(np.minimum(lengths[inter.row], lengths[inter.col]), 1)
            keep = inter.data / smaller >= args.overlap
            graph = csr_matrix((np.ones(keep.sum()), (inter.row[keep], inter.col[keep])), shape=(len(sel),) * 2)
            n_comp, comp = connected_components(graph, directed=False)
            groups = [np.nonzero(comp == k)[0] for k in range(n_comp)]
        for members in groups:
            entries = np.concatenate([rows[m] for m in members])
            g, f, w = ids_all[entries], entry_frame[entries], w_all[entries]
            if weighted:                               # one vote per (view, Gaussian): the max weight
                key = f * n_g + g
                order = np.lexsort((-w, key))
                first = np.ones(len(order), bool)
                first[1:] = key[order][1:] != key[order][:-1]
                g, w = g[order][first], w[order][first]
            cand, inv = np.unique(g, return_inverse=True)
            hits = np.bincount(inv, weights=w)
            member_frames = np.unique(frame[sel[members]])
            seen = np.asarray(vis_csc[:, cand][member_frames].sum(0)).ravel()
            ratio = hits / np.maximum(seen, 1e-12)
            out.append((cand, ratio, int(c), sel[members], member_frames))
    return out, vis_bin


def merge_scene(cache: Path, args, saga20: list[str], base: dict | None = None, scene: str = "") -> dict:
    from category_priors.prediction_finalization import (finalize_prediction, prediction_output_payload)

    d = np.load(cache)
    xyz, n_g = d["xyz"], len(d["xyz"])
    score = d["mask_score"]
    candidates, vis_bin = instance_candidates(d, args, saga20)
    instances = []                                   # (gaussian ids, class, score, ratio, views)
    for cand, ratio, c, mask_rows, member_frames in candidates:
        keep_g = ratio >= 0.5
        gauss, ratio = cand[keep_g], ratio[keep_g]
        if len(gauss) < args.min_gaussians:
            continue
        s = float(score[mask_rows].mean()) * args.df_score_scale
        if args.consistency:
            shown = np.asarray(vis_bin[:, gauss].sum(1)).ravel() >= 0.3 * len(gauss)
            s *= min(1.0, len(member_frames) / max(int(shown.sum()), 1))
        instances.append((gauss, c, s, ratio, member_frames))
    n_frames = len(d["frames"])
    vis_off = d["vis_off"]
    from category_priors.open_vocab_names import SMALL_TARGETS

    small_ids = {saga20.index(c) for c in SMALL_TARGETS if c in saga20}

    def diag(gauss):
        from category_priors.evaluator import obb_diagonal

        core = gauss[~d["big"][gauss]]
        return obb_diagonal(xyz[core if len(core) >= 3 else gauss])

    if base is not None and args.route == "class":
        instances = [t for t in instances if t[1] in small_ids]
    elif base is not None:
        cap = args.df_max_diag if args.df_max_diag is not None else args.small_diag
        instances = [t for t in instances if diag(t[0]) <= cap]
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
    allowed = cut_allowed(instances, xyz, d["big"], saga20, args, scene) if base is not None else None
    if allowed is not None and args.cut_max_diag is not None and instances:   # only small ones may cut
        allowed[:len(instances)] &= np.asarray([diag(t[0]) <= args.cut_max_diag for t in instances])
        print(f"{scene}: cut allowed after size cap {int(allowed[:len(instances)].sum())}", flush=True)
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
    observed = d["observed"] if "observed" in d.files else np.asarray(vis_bin.sum(0)).ravel() > 0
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
        protected = np.zeros(n_g, bool)
        for key, inst in base["instances"].items():
            if inst["class"] not in class_names:
                continue
            if args.route == "class" and class_names.index(inst["class"]) in small_ids:
                continue
            if args.route == "size":
                own = np.nonzero(base_labels == int(key))[0]
                if len(own) < 3:
                    continue
                if diag(own) <= args.small_diag:
                    # a small base instance stays only where the detection-first branch left it alone
                    if args.base_small_keep is None or (labels[own] >= 0).mean() >= args.base_small_keep:
                        continue
                elif args.protect_large:
                    protected[own] = True
            raw = offset + int(key)
            merged[base_labels == int(key)] = raw
            row = np.zeros(len(class_names))
            row[class_names.index(inst["class"])] = float(inst["score"])
            ratios[raw] = row
        # --protect-large: only add, never cut a large base instance; --cut lets the allowed
        # detection-first instances (prior-sized, or the oracle's true ones) cut it anyway
        claim = (labels >= 0) & (~protected | allowed[np.maximum(labels, 0)])
        merged[claim] = labels[claim]
        left = np.bincount(labels[claim], minlength=max(len(instances), 1))
        for raw in [r for r in ratios if r < offset and left[r] < args.min_gaussians]:
            merged[merged == raw] = -1
            del ratios[raw]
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
    parser.add_argument("--lift", choices=("max", "project", "weighted"), default="max",
                        help="max: strongest Gaussian per pixel; project: Gaussians on the rendered surface")
    parser.add_argument("--depth-tol", type=float, default=0.03, help="project: |z - depth| < tol + 1%% depth (m)")
    parser.add_argument("--min-weight", type=float, default=0.01, help="weighted: least alpha*T sum kept")
    parser.add_argument("--group", choices=("link", "gt"), default="link", help="gt: group masks by GT object (diagnosis)")
    parser.add_argument("--link", choices=("overlap", "consensus"), default="overlap")
    parser.add_argument("--oracle-match", type=Path, default=None,
                        help="diagnosis: tag each predicted mask with the GT object it covers (make_gt_object_masks dir)")
    parser.add_argument("--consensus", type=float, default=0.9, help="view-consensus rate to merge (MaskClustering)")
    parser.add_argument("--size-prior", type=Path, default=None, help="class size prior refusing too-large merges")
    parser.add_argument("--prior-tau", type=float, default=2.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--consistency", action="store_true")
    parser.add_argument("--min-gaussians", type=int, default=3)
    parser.add_argument("--spread", type=float, default=0.05)
    parser.add_argument("--assign", choices=("ratio", "smallest"), default="ratio")
    parser.add_argument("--base", type=Path, default=None,
                        help="base pipeline predictions: keep their non-small classes, small classes from here")
    parser.add_argument("--route", choices=("class", "size"), default="class")
    parser.add_argument("--small-diag", type=float, default=0.886, help="size route: PCA-OBB diagonal (m), as the metric")
    parser.add_argument("--df-max-diag", type=float, default=None,
                        help="size route: largest detection-first instance kept (m; default --small-diag)")
    parser.add_argument("--df-score-scale", type=float, default=1.0,
                        help="multiply detection-first scores (0.3: ranked after every base instance, whose scores are >= 0.3)")
    parser.add_argument("--protect-large", action="store_true",
                        help="size route: detection-first instances never take Gaussians of a large base instance")
    parser.add_argument("--base-small-keep", type=float, default=None,
                        help="size route: keep a small base instance when < this share of its Gaussians is claimed")
    parser.add_argument("--cut", choices=("none", "all", "prior", "oracle"), default="none",
                        help="with --protect-large: which detection-first instances may still cut a large base instance")
    parser.add_argument("--cut-prior", type=Path, default=None, help="--cut prior: size prior file")
    parser.add_argument("--cut-mode", choices=("class", "shuffle", "agnostic"), default="class")
    parser.add_argument("--cut-seed", type=int, default=0)
    parser.add_argument("--cut-gate", choices=("range", "chi2"), default="range")
    parser.add_argument("--cut-tau", type=float, default=2.0)
    parser.add_argument("--cut-max-diag", type=float, default=None,
                        help="only detection-first instances at most this PCA-OBB diagonal (m) may cut")
    parser.add_argument("--cut-gt", type=Path, default=None, help="--cut oracle: GT npz dir (diagnosis only)")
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
