"""Would lifting 2D masks to Gaussians form the small objects the pipeline misses? (GPU)

For each small GT object (same definition as ``tools/small_object_funnel.py``: SAGA20
class, >= 100 vertices, PCA-OBB diagonal <= 0.886 m; vertices mapped to their nearest
Gaussian within 5 cm), every training view is rendered with the per-pixel strongest
Gaussian (``render_with_max_contributor``, the renderer semantic voting already uses) and
compared with the GroundingDINO+SAM masks of that view:

L1 (2D) verdict per object
    never_visible        fewer than ``--min-visible`` pixels in every view
    undetected           visible, but no mask covers >= 50 % of its pixels in any view
    detected_wrong_class covered by some mask, never by a mask of its own class
    detected             covered >= 50 % by a mask of its own class in >= 1 view

Lifting ceiling per object (Gaussian domain)
    lift_best_view_iou   best IoU between the object's Gaussians and the strongest
                         Gaussians under one own-class mask in one view
    lift_union_iou       IoU with the union of all own-class masks' Gaussians that touch it
                         (an oracle merge across views)

and per scene the load of lifted small-class masks that touch no small GT object
(false-positive pressure on any lifting mechanism).

    python tools/mask_lift_probe.py --gt <gt_dir> --saga-root <run>/saga_root \
        --work <run>/work --scenes <run>/scenes.json --sh-degree 3 --output lift.json
"""
from __future__ import annotations

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
ALIAS_32 = {"flower": "plant", "foliage": "plant", "lighting": "lamp"}


def class_of_label(index: int, classes_32: tuple[str, ...], saga20: list[str]) -> str | None:
    name = ALIAS_32.get(classes_32[index], classes_32[index])
    return name if name in saga20 else None


def small_objects(scene: str, gt_dir: Path, xyz: np.ndarray, radius: float,
                  min_vertices: int, small_diag: float, saga20: list[str],
                  include_large: bool = False) -> list[dict]:
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, obb_diagonal

    coords, gt = load_ground_truth_npz(gt_dir / f"{scene}.npz", scene)
    distance, nearest = cKDTree(xyz).query(coords, k=1, distance_upper_bound=radius, workers=-1)
    mapped = np.isfinite(distance) & (nearest < len(xyz))
    objects = []
    for class_id, class_name in enumerate(saga20):
        class_mask = gt.semantic == class_id
        for instance_id in np.unique(gt.instance[class_mask]):
            if instance_id < 0:
                continue
            mask = class_mask & (gt.instance == instance_id)
            if int(mask.sum()) < min_vertices:
                continue
            small = obb_diagonal(coords[mask]) <= small_diag
            if not small and not include_large:
                continue
            gaussians = np.unique(nearest[mask & mapped])
            if len(gaussians):
                objects.append({"class": class_name, "gt_instance": int(instance_id),
                                "gaussians": gaussians, "small": bool(small)})
    return objects


def metric_size_ok(mask, valid, safe, xyz, camera, priors, name) -> bool:
    """Is the mask's metric size (box diagonal in pixels x median depth of its strongest
    Gaussians / focal length) within the class prior's diagonal range [d / tau, d * tau]?"""
    import math

    import torch

    if name is None or name not in priors.table:
        return True
    ids = safe[mask & valid]
    if ids.numel() < 3:
        return False
    points = torch.from_numpy(xyz[ids.numpy()]).float()
    view = camera.world_view_transform.detach().cpu().float()
    depth = (torch.cat([points, torch.ones(len(points), 1)], 1) @ view)[:, 2]
    depth = float(depth.median())
    if depth <= 0:
        return False
    rows = torch.nonzero(mask.any(dim=1)).flatten()
    cols = torch.nonzero(mask.any(dim=0)).flatten()
    diag_px = math.hypot(float(rows.max() - rows.min() + 1), float(cols.max() - cols.min() + 1))
    focal = camera.image_width / (2.0 * math.tan(camera.FoVx / 2.0))
    size = diag_px * depth / focal
    prior_diag = float(np.linalg.norm(np.exp(priors.table[name][0])))
    return abs(math.log(size / prior_diag)) <= math.log(priors.tau)


def probe_scene(scene: str, args, saga20: list[str], small_diag: float) -> dict:
    base = args.saga_root / scene
    masks_dir = args.work / scene / "masks"
    temporary = None
    if not masks_dir.is_dir() and (args.work / scene / "masks.tar.zst").is_file():
        from tools.with_masks import resolve_masks

        command, temporary = resolve_masks(["--masks-path", str(masks_dir)], args.scratch)
        masks_dir = Path(command[1])
    try:
        return _probe(scene, args, saga20, small_diag, base, masks_dir)
    finally:
        if temporary is not None:
            temporary.cleanup()


def _probe(scene, args, saga20, small_diag, base, masks_dir) -> dict:
    import torch

    from arguments import ModelParams, PipelineParams
    from category_priors.semantic_voting import load_mask_and_labels
    from gaussian_renderer import render_with_max_contributor
    from postprocess import DEFAULT_CLASSES, _load_cameras
    from scene.gaussian_model import GaussianModel

    parser = ArgumentParser()
    model, pipe = ModelParams(parser), PipelineParams(parser)
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    run_args = parser.parse_args([
        "--sh_degree", str(args.sh_degree),
        "--images_path", str(base / "fastRecon/dense/sparse/0/images"),
        "--sparse_path", str(base / "fastRecon/dense/sparse/0"),
        "--point_cloud_path", str(base / PLY),
        "--masks_path", str(masks_dir),
        "--labels_path", str(args.work / scene / "labels"),
    ])
    gs_model = GaussianModel(args.sh_degree)
    gs_model.load_ply(run_args.point_cloud_path)
    xyz = gs_model.get_xyz.detach().cpu().numpy()
    count = len(xyz)
    objects = small_objects(scene, args.gt, xyz, args.radius, args.min_vertices, small_diag, saga20)
    owner = np.full(count, -1, dtype=np.int64)
    for index, obj in enumerate(objects):
        owner[obj["gaussians"]] = index
    owner_t = torch.from_numpy(owner)
    cameras = _load_cameras(run_args)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    classes_32 = tuple(DEFAULT_CLASSES)
    lift_classes = set(args.lift_classes)

    n = len(objects)
    max_visible = np.zeros(n, dtype=np.int64)
    best_any = np.zeros(n)
    best_own = np.zeros(n)
    best_view_iou = np.zeros(n)
    union_sets: list[set] = [set() for _ in range(n)]
    cover_labels: list[dict] = [{} for _ in range(n)]
    cover_ratio = np.full(n, np.inf)
    sizes = np.asarray([len(o["gaussians"]) for o in objects], dtype=np.int64)
    lifted_masks = lifted_touching = 0
    lifted_by_class: dict[str, int] = {}
    # per-Gaussian 2D class votes: pixels where the Gaussian is the strongest contributor,
    # and how many of them lie inside a mask of each SAGA20 class (union per view)
    n_cls = len(saga20)
    seen = torch.zeros(count, dtype=torch.int32)
    hits = torch.zeros(count * n_cls, dtype=torch.int32)

    extra_args = None
    extra_stats = {"loaded": 0, "kept": 0}
    size_prior = None
    if args.extra_masks is not None:
        import copy

        extra_args = copy.copy(run_args)
        extra_args.masks_path = str(args.extra_masks / scene / "masks")
        extra_args.labels_path = str(args.extra_masks / scene / "labels")
        if args.extra_size_check != "off":
            from category_priors.size_prior import PriorTable

            size_prior = PriorTable(args.extra_prior_path, tuple(saga20), args.extra_size_check,
                                    args.extra_prior_seed, gate="range", tau=args.extra_tau)

    for camera in cameras:
        loaded = load_mask_and_labels(run_args, camera)
        extra = None
        if extra_args is not None and os.path.isfile(os.path.join(extra_args.labels_path,
                                                                   f"{camera.image_name}.pt")):
            extra = load_mask_and_labels(extra_args, camera)
        if loaded is None and extra is None:
            continue
        with torch.no_grad():
            render = render_with_max_contributor(camera, gs_model, run_args, bg)
        contributor = render["max_contributor"].detach().cpu().long()
        valid = (contributor >= 0) & (contributor < count) & (render["max_contribute"].detach().cpu() > 0)
        safe = contributor.clamp(0, count - 1)
        if loaded is None:
            loaded = (torch.zeros((0, *contributor.shape), dtype=torch.bool),
                      torch.zeros(0, dtype=torch.long))
        masks, labels = loaded
        if extra is not None:
            extra_masks, extra_labels = extra
            extra_stats["loaded"] += len(extra_labels)
            keep = [i for i in range(len(extra_labels))
                    if size_prior is None or metric_size_ok(
                        extra_masks[i], valid, safe, xyz, camera, size_prior,
                        class_of_label(int(extra_labels[i]), classes_32, saga20))]
            extra_stats["kept"] += len(keep)
            if keep:
                masks = torch.cat([masks, extra_masks[keep]])
                labels = torch.cat([labels.long(), extra_labels[keep].long()])
        pixel_owner = torch.where(valid, owner_t[safe], torch.full_like(safe, -1))
        visible_ids = safe[valid]
        seen.index_add_(0, visible_ids, torch.ones_like(visible_ids, dtype=torch.int32))
        class_union: dict[int, torch.Tensor] = {}
        for mask, label in zip(masks, labels.tolist()):
            name = class_of_label(int(label), classes_32, saga20)
            if name is None:
                continue
            ci = saga20.index(name)
            class_union[ci] = class_union[ci] | mask if ci in class_union else mask.clone()
        for ci, union_mask in class_union.items():
            ids = safe[union_mask & valid]
            hits.index_add_(0, ids * n_cls + ci, torch.ones_like(ids, dtype=torch.int32))
        visible = torch.bincount(pixel_owner[pixel_owner >= 0], minlength=n).numpy() if n else np.zeros(0)
        max_visible = np.maximum(max_visible, visible)
        for mask, label in zip(masks, labels.tolist()):
            name = class_of_label(int(label), classes_32, saga20)
            inside = pixel_owner[mask]
            inside = inside[inside >= 0]
            hit = torch.bincount(inside, minlength=n).numpy() if n else np.zeros(0)
            if n:
                coverage = np.where(visible >= args.min_visible, hit / np.maximum(visible, 1), 0.0)
                best_any = np.maximum(best_any, coverage)
                mask_area = int(mask.sum())
                for k in np.nonzero(coverage >= 0.5)[0]:
                    key = f"{classes_32[int(label)]}"
                    cover_labels[k][key] = cover_labels[k].get(key, 0) + 1
                    # how much bigger than the object is the covering mask?
                    ratio = mask_area / max(int(visible[k]), 1)
                    cover_ratio[k] = min(cover_ratio[k], ratio)
            lifted = None
            if name in lift_classes:
                lifted = torch.unique(safe[mask & valid]).numpy()
                lifted_masks += 1
                lifted_by_class[name] = lifted_by_class.get(name, 0) + 1
            touched = False
            for k in np.nonzero(hit)[0] if n else ():
                if objects[k]["class"] != name:
                    continue
                if visible[k] >= args.min_visible:
                    best_own[k] = max(best_own[k], hit[k] / visible[k])
                if lifted is not None:
                    inter = int(np.count_nonzero(owner[lifted] == k))
                    iou = inter / (sizes[k] + len(lifted) - inter)
                    best_view_iou[k] = max(best_view_iou[k], iou)
                    if inter:
                        touched = True
                        union_sets[k].update(lifted.tolist())
            lifted_touching += int(touched)
        del render

    if args.save_votes is not None:
        args.save_votes.mkdir(parents=True, exist_ok=True)
        seen_np = seen.numpy()
        observed_ids = np.flatnonzero(seen_np > 0)
        np.savez_compressed(args.save_votes / f"{scene}.npz", ids=observed_ids.astype(np.int64),
                            seen=seen_np[observed_ids],
                            hits=hits.numpy().reshape(count, n_cls)[observed_ids],
                            count=np.int64(count), classes=np.asarray(saga20))
    component_iou, own_frac, components = vote_components(
        xyz, seen.numpy(), hits.numpy().reshape(count, n_cls), objects, saga20, args,
        all_objects=small_objects(scene, args.gt, xyz, args.radius, args.min_vertices,
                                  small_diag, saga20, include_large=True))

    records = []
    for k, obj in enumerate(objects):
        union = np.fromiter(union_sets[k], dtype=np.int64) if union_sets[k] else np.zeros(0, np.int64)
        inter = int(np.count_nonzero(owner[union] == k)) if len(union) else 0
        union_iou = inter / (sizes[k] + len(union) - inter) if len(union) else 0.0
        if max_visible[k] < args.min_visible:
            verdict = "never_visible"
        elif best_own[k] >= 0.5:
            verdict = "detected"
        elif best_any[k] >= 0.5:
            verdict = "detected_wrong_class"
        else:
            verdict = "undetected"
        records.append({
            "scene": scene, "class": obj["class"], "gt_instance": obj["gt_instance"],
            "gaussians": int(sizes[k]), "max_visible_px": int(max_visible[k]),
            "best_cover_any": round(float(best_any[k]), 3),
            "best_cover_own": round(float(best_own[k]), 3), "l1": verdict,
            "lift_best_view_iou": round(float(best_view_iou[k]), 4),
            "lift_union_iou": round(float(union_iou), 4),
            "covering_labels": dict(sorted(cover_labels[k].items(), key=lambda kv: -kv[1])[:5]),
            "tightest_cover_area_ratio": None if not np.isfinite(cover_ratio[k]) else round(float(cover_ratio[k]), 2),
            "gvote_own_frac": round(float(own_frac[k]), 3),
            "gvote_component_iou": round(float(component_iou[k]), 4),
        })
    torch.cuda.empty_cache()
    return {"records": records, "extra_masks": extra_stats, "lifted_masks": lifted_masks,
            "lifted_masks_touching_small_gt": lifted_touching,
            "lifted_by_class": lifted_by_class, "components": components}


def vote_components(xyz, seen, hits, objects, saga20, args, all_objects):
    """Gaussians whose strongest-contributor pixels lie mostly in masks of one class,
    grouped into 3D connected components (``--cc-radius``); each component is matched to
    the GT objects of that class (Gaussian-domain IoU)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from category_priors.size_prior import robust_extents

    ratio = hits / np.maximum(seen, 1)[:, None]
    observed = seen >= args.min_seen
    component_iou = np.zeros(len(objects))
    own_frac = np.zeros(len(objects))
    for k, obj in enumerate(objects):
        ci = saga20.index(obj["class"])
        g = obj["gaussians"]
        own_frac[k] = np.mean(observed[g] & (ratio[g, ci] >= args.vote_min))
    small_index = {(o["class"], o["gt_instance"]): k for k, o in enumerate(objects)}
    wanted = {o["class"] for o in objects} | set(args.lift_classes)
    components = []
    for name in sorted(wanted):
        ci = saga20.index(name)
        chosen = np.flatnonzero(observed & (ratio[:, ci] >= args.vote_min))
        if len(chosen) < args.min_component or len(chosen) > args.max_selected:
            continue
        pairs = cKDTree(xyz[chosen]).query_pairs(args.cc_radius, output_type="ndarray")
        if len(pairs):
            graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                               shape=(len(chosen), len(chosen)))
        else:
            graph = coo_matrix((len(chosen), len(chosen)))
        _, comp = connected_components(graph, directed=False)
        sizes = np.bincount(comp)
        gt_sets = [o for o in all_objects if o["class"] == name]
        for c in np.flatnonzero(sizes >= args.min_component):
            members = chosen[comp == c]
            best, best_gt, best_small = 0.0, None, False
            for o in gt_sets:
                inter = np.intersect1d(members, o["gaussians"], assume_unique=True).size
                if not inter:
                    continue
                iou = inter / (len(members) + len(o["gaussians"]) - inter)
                if iou > best:
                    best, best_gt, best_small = iou, o["gt_instance"], o["small"]
                key = (name, o["gt_instance"])
                if key in small_index:
                    k = small_index[key]
                    component_iou[k] = max(component_iou[k], iou)
            components.append({
                "class": name, "support": int(len(members)),
                "extents_m": [round(float(v), 4)
                              for v in robust_extents(xyz[members].astype(np.float64))],
                "mean_vote": round(float(ratio[members, ci].mean()), 3),
                "best_gt": best_gt, "best_gt_small": best_small,
                "best_iou": round(float(best), 4)})
    return component_iou, own_frac, components


def summarise(records: list[dict]) -> dict:
    from collections import Counter

    summary = {"objects": len(records), "l1": dict(Counter(r["l1"] for r in records).most_common())}
    for key in ("lift_best_view_iou", "lift_union_iou", "gvote_component_iou"):
        summary[key] = {f">={t}": sum(r[key] >= t for r in records) for t in (0.25, 0.5)}
    by_class = {}
    for name in sorted({r["class"] for r in records}):
        members = [r for r in records if r["class"] == name]
        by_class[name] = {"n": len(members),
                          "detected": sum(r["l1"] == "detected" for r in members),
                          "lift_union_ge_0p25": sum(r["lift_union_iou"] >= 0.25 for r in members),
                          "gvote_cc_ge_0p25": sum(r["gvote_component_iou"] >= 0.25 for r in members)}
    summary["by_class"] = by_class
    return summary


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--sh-degree", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/mask-lift-probe"))
    parser.add_argument("--only", nargs="*", default=None, help="subset of scenes")
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-vertices", type=int, default=100)
    parser.add_argument("--min-visible", type=int, default=20)
    parser.add_argument("--extra-masks", type=Path, default=None,
                        help="root of additional per-scene masks/labels (tools/zoom_detect.py)")
    parser.add_argument("--extra-size-check", choices=("off", "prior", "shuffle", "agnostic"),
                        default="off", help="metric-size check of the extra masks by class prior")
    parser.add_argument("--extra-prior-path", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--extra-prior-seed", type=int, default=0)
    parser.add_argument("--extra-tau", type=float, default=3.0)
    parser.add_argument("--save-votes", type=Path, default=None,
                        help="directory for per-scene per-Gaussian vote arrays (npz)")
    parser.add_argument("--min-seen", type=int, default=3,
                        help="strongest-contributor pixels a Gaussian needs to be voted")
    parser.add_argument("--vote-min", type=float, default=0.5)
    parser.add_argument("--cc-radius", type=float, default=0.05)
    parser.add_argument("--min-component", type=int, default=5)
    parser.add_argument("--max-selected", type=int, default=400000)
    parser.add_argument("--lift-classes", nargs="+",
                        default=["book", "cup", "phone", "socket", "switch"])
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.taxonomy import load_taxonomy

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    small_diag = load_evaluation_strata().small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if args.only:
        scenes = [s for s in scenes if s in set(args.only)]
    records, per_scene = [], {}
    for scene in scenes:
        result = probe_scene(scene, args, saga20, small_diag)
        records.extend(result.pop("records"))
        per_scene[scene] = result
        print(f"{scene}: {sum(r['scene'] == scene for r in records)} small GT, {result}", flush=True)
    payload = {"summary": summarise(records), "per_scene": per_scene, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
