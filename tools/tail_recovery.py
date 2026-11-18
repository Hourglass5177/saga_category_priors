"""Recover instances that the global clustering never formed.

B0 clusters a 10k sample of the whole scene and needs 10 of those samples, so an
object below ~1,500 Gaussians cannot become an instance. Here each 2D mask is
lifted on its own, with category knowledge deciding two things:

* **how large the object may be** -- the class's metric size (90th percentile of
  its bounding-box diagonal) bounds both the growing radius and the final check;
* **which Gaussians belong to it** -- SAGA already stores a 32-d semantic
  feature per Gaussian and a 32-d text feature per class
  (``saga/labels/label_features.pt``). Region growing only accepts Gaussians
  whose similarity to the class clears a threshold calibrated *inside this scene*
  from the class's own masks, instead of one global constant.

The v1 lesson: pure max-contributor ownership returns the surface a small object
sits on, so the seed set is only the start; growth is bounded by similarity,
radius and step count, and a second view must confirm the result with a mask of
the same class.

    python tools/tail_recovery.py --scene scene0019_01 \
        --saga-root /root/autodl-tmp/saga/data/scannet-saga \
        --output /root/autodl-tmp/outputs/recovery/scene0019_01.json \
        --priors configs/baseline/metric-priors-train.json --mode category
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arguments import ModelParams, PipelineParams  # noqa: E402
from category_priors.candidate_bank import SAGA20_CLASSES  # noqa: E402
from category_priors.semantic_voting import load_mask_and_labels  # noqa: E402
from gaussian_renderer import render_with_max_contributor  # noqa: E402
from postprocess import DEFAULT_CLASSES, _load_cameras  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from scene.gaussian_model_ff import FeatureGaussianModel  # noqa: E402

MIN_AREA = 64
MAX_AREA = 6000
BORDER = 8
MIN_INSIDE = 1
MIN_RATIO = 0.5
MIN_VIEWS = 2
MAX_VIEW_DISTANCE = 4.0
GROW_ROUNDS = 3
GROW_K = 16
GROW_CAP = 6          # grown set may not exceed this multiple of the seed set
MAP_CACHE = 3


def build_args(scene_root: Path):
    parser = argparse.ArgumentParser()
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parsed = parser.parse_args([])
    args = argparse.Namespace(**vars(model.extract(parsed)))
    args.__dict__.update(vars(pipeline.extract(parsed)))
    args.sh_degree = 0
    args.feature_dim = 32
    args.semantic_feature_dim = 32
    args.images_path = str(scene_root / "fastRecon/dense/sparse/0/images")
    args.sparse_path = str(scene_root / "fastRecon/dense/sparse/0")
    args.masks_path = str(scene_root / "saga/masks")
    args.labels_path = str(scene_root / "saga/labels")
    args.label_features_path = str(scene_root / "saga/labels/label_features.pt")
    args.contrastive_feature_point_cloud_path = str(
        scene_root / "saga/contrastive_feature_point_cloud.ply")
    args.white_background = False
    args.classes = list(DEFAULT_CLASSES)
    return args


def load_priors(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    taxonomy = json.loads((ROOT / "category_priors/default_taxonomy.json").read_text(encoding="utf-8"))
    inverse = {canonical.lower(): raw for raw, canonical in
               taxonomy["dataset_mappings"]["scannet200"].items()}
    names = [name.lower() for name in payload["class_names"]]
    index = {name: position for position, name in enumerate(names)}
    table = {}
    for canonical, raw in inverse.items():
        position = index.get(raw)
        if position is None:
            continue
        mean = np.asarray(payload["log_dimensions_mean"][position], dtype=float)
        std = np.asarray(payload["log_dimensions_std"][position], dtype=float)
        table[canonical] = {
            "mean": mean, "std": std,
            "radius_m": float(np.exp(np.max(mean + 1.2816 * std))),
            "valid": bool(payload["valid"][position]),
        }
    return table


def render_map(camera, gs_model, args, background):
    render = render_with_max_contributor(camera, gs_model, args, background)
    contributor = render["max_contributor"].detach().cpu().long()
    contribution = render["max_contribute"].detach().cpu()
    gaussians = int(gs_model.get_xyz.shape[0])
    valid = ((contributor >= 0) & (contributor < gaussians)
             & torch.isfinite(contribution) & (contribution > 0))
    return contributor.numpy(), valid.numpy()


def project(camera, xyz: np.ndarray):
    """World XYZ -> pixel coordinates. ``full_proj_transform`` acts on row
    vectors and the image row index grows with +ndc.y (verified by self-hit)."""
    matrix = camera.full_proj_transform.detach().cpu().numpy()
    points = np.concatenate((xyz, np.ones((len(xyz), 1))), axis=1) @ matrix
    depth = points[:, 3]
    front = np.abs(depth) > 1e-6
    ndc = points[:, :3] / np.where(front, depth, 1.0)[:, None]
    x = (ndc[:, 0] * 0.5 + 0.5) * camera.image_width
    y = (ndc[:, 1] * 0.5 + 0.5) * camera.image_height
    return x, y, front


def grow(seeds: np.ndarray, similarity: np.ndarray, xyz: np.ndarray, tree,
         threshold: float, radius: float, centroid: np.ndarray) -> np.ndarray:
    selected = set(int(v) for v in seeds)
    frontier = np.asarray(sorted(selected), dtype=np.int64)
    limit = min(len(xyz), GROW_CAP * max(len(seeds), 1))
    for _ in range(GROW_ROUNDS):
        if not len(frontier) or len(selected) >= limit:
            break
        _, neighbours = tree.query(xyz[frontier], k=GROW_K + 1, workers=-1)
        candidates = np.unique(neighbours.reshape(-1))
        candidates = candidates[(similarity[candidates] >= threshold)
                                & (np.linalg.norm(xyz[candidates] - centroid, axis=1) <= radius)]
        fresh = np.asarray([c for c in candidates if int(c) not in selected], dtype=np.int64)
        if not len(fresh):
            break
        room = limit - len(selected)
        fresh = fresh[:room]
        selected.update(int(v) for v in fresh)
        frontier = fresh
    return np.asarray(sorted(selected), dtype=np.int64)


def class_accept(members_xyz: np.ndarray, class_name: str, priors: dict, mode: str):
    if len(members_xyz) < 3:
        return False, {"reason": "fewer_than_three"}
    extent = members_xyz.max(0) - members_xyz.min(0)
    diagonal = float(np.linalg.norm(extent))
    evidence = {"bbox_diag_m": round(diagonal, 4), "points": int(len(members_xyz))}
    if diagonal <= 0:
        return False, {**evidence, "reason": "degenerate"}
    if mode != "category":
        return True, evidence
    prior = priors.get(class_name)
    if not prior or not prior["valid"]:
        return True, {**evidence, "prior": "missing"}
    observed = np.log(np.clip(np.sort(extent)[::-1], 1e-3, None))
    z = (observed - prior["mean"]) / np.clip(prior["std"], 1e-3, None)
    outside = int(np.sum(np.abs(z) > 2.0))
    evidence.update(z_score=[round(float(v), 2) for v in z], outside_axes=outside)
    return outside <= 1, evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--priors", type=Path)
    parser.add_argument("--mode", choices=("generic", "category"), default="category")
    parser.add_argument("--max-masks", type=int, default=0)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    scene_root = args.saga_root / args.scene
    argv = build_args(scene_root)
    cameras = _load_cameras(argv)
    gs_model = GaussianModel(0)
    gs_model.load_ply(str(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"))
    features = FeatureGaussianModel(argv.feature_dim, argv.semantic_feature_dim)
    features.load_ply(argv.contrastive_feature_point_cloud_path)
    for model in (gs_model, features):
        for value in vars(model).values():
            if isinstance(value, torch.Tensor) and value.is_leaf:
                value.requires_grad_(False)
    background = torch.tensor([1, 1, 1] if argv.white_background else [0, 0, 0],
                              dtype=torch.float32, device="cuda")
    xyz = gs_model.get_xyz.detach().cpu().numpy()
    semantic = F.normalize(features.get_point_semantic_features.detach().cpu().float(), dim=-1).numpy()
    label_features = torch.load(argv.label_features_path, map_location="cpu")
    text = F.normalize(torch.as_tensor(label_features).float(), dim=-1).numpy()
    class_index = {name: position for position, name in enumerate(DEFAULT_CLASSES)}
    priors = load_priors(args.priors) if args.priors else {}
    tree = cKDTree(xyz)

    maps: OrderedDict = OrderedDict()

    def get_map(camera):
        if camera.image_name in maps:
            maps.move_to_end(camera.image_name)
            return maps[camera.image_name]
        maps[camera.image_name] = render_map(camera, gs_model, argv, background)
        while len(maps) > MAP_CACHE:
            maps.popitem(last=False)
        return maps[camera.image_name]

    # Pass 1: candidate masks plus, per frame, the class masks available for the
    # cross-view check.
    candidates, class_masks = [], {}
    for camera in cameras:
        pair = load_mask_and_labels(argv, camera)
        if pair is None:
            continue
        masks, labels = pair
        masks = masks.numpy()
        labels = labels.numpy()
        by_class = {}
        for index, mask in enumerate(masks):
            by_class.setdefault(int(labels[index]), []).append(mask)
        class_masks[camera.image_name] = by_class
        for index, mask in enumerate(masks):
            area = int(mask.sum())
            if area < MIN_AREA or area > MAX_AREA:
                continue
            name = DEFAULT_CLASSES[int(labels[index])]
            if name not in SAGA20_CLASSES:
                continue
            rows, cols = np.where(mask)
            if (rows.min() < BORDER or cols.min() < BORDER
                    or rows.max() >= mask.shape[0] - BORDER
                    or cols.max() >= mask.shape[1] - BORDER):
                continue
            candidates.append((camera, mask, name, area, int(labels[index])))
    if args.max_masks:
        candidates = candidates[: args.max_masks]
    print(f"{args.scene}: {len(candidates)} candidate masks", flush=True)

    # Pass 2a: seed membership and the similarity each class shows in this scene.
    # The semantic head is weak in absolute terms (cosines sit near 0 with a thin
    # tail), so the threshold has to be read off the scene's own distribution for
    # that class, not a global constant.
    class_quantile = {}
    for name in sorted({c[2] for c in candidates}):
        sim = semantic @ text[class_index[name]]
        class_quantile[name] = float(np.quantile(sim, 0.995))
    seeds_by_candidate, sims_by_class = [], {}
    for camera, mask, name, area, label in candidates:
        contributor, valid = get_map(camera)
        inside = np.bincount(contributor[mask & valid], minlength=len(xyz))
        total = np.bincount(contributor[valid], minlength=len(xyz))
        ratio = inside / np.maximum(total, 1)
        members = np.flatnonzero((inside >= MIN_INSIDE) & (ratio >= MIN_RATIO))
        similarity = semantic @ text[class_index[name]]
        seeds_by_candidate.append((members, similarity))
        if len(members):
            sims_by_class.setdefault(name, []).append(np.median(similarity[members]))

    thresholds = {}
    for name, medians in sims_by_class.items():
        seed_median = float(np.median(medians))
        thresholds[name] = max(class_quantile.get(name, 0.0), seed_median)
    print(f"{args.scene}: thresholds "
          f"{ {k: round(v, 3) for k, v in sorted(thresholds.items())} }", flush=True)

    centers = np.stack([c.camera_center.detach().cpu().numpy() for c in cameras])
    funnel = {"candidates": len(candidates), "with_members": 0, "with_view_support": 0,
              "rejected_size": 0, "accepted": 0, "rejected_views": 0}
    results = []
    for (camera, mask, name, area, label), (members, similarity) in zip(candidates, seeds_by_candidate):
        if len(members) < 3:
            continue
        funnel["with_members"] += 1
        threshold = (float(np.quantile(similarity, 0.995)) if args.mode == "generic"
                     else thresholds.get(name, float(np.quantile(similarity, 0.995))))
        radius = (float(np.exp(np.max(priors[name]["mean"] + 1.2816 * priors[name]["std"])))
                  if (args.mode == "category" and name in priors and priors[name]["valid"])
                  else 4.0 * float(np.sqrt(area)) * 0.01)
        grown = grow(members, similarity, xyz, tree, threshold, radius, xyz[members].mean(0))

        centroid = xyz[grown].mean(0)
        distance = np.linalg.norm(centers - centroid, axis=1)
        support, views = 0, []
        for position in np.argsort(distance):
            if distance[position] > MAX_VIEW_DISTANCE or support >= 2:
                break
            other = cameras[position]
            if other.image_name == camera.image_name:
                continue
            x, y, front = project(other, xyz[grown])
            ok = front & (x >= 0) & (x < other.image_width) & (y >= 0) & (y < other.image_height)
            if ok.sum() < 3:
                continue
            xs = np.clip(x[ok].astype(int), 0, other.image_width - 1)
            ys = np.clip(y[ok].astype(int), 0, other.image_height - 1)
            best = 0.0
            for other_mask in class_masks.get(other.image_name, {}).get(label, []):
                best = max(best, float(other_mask[ys, xs].mean()))
            if best >= 0.6:
                support += 1
                views.append(other.image_name)
        if support + 1 < MIN_VIEWS:
            funnel["rejected_views"] += 1
            continue
        funnel["with_view_support"] += 1
        accepted, evidence = class_accept(xyz[grown], name, priors, args.mode)
        if not accepted:
            funnel["rejected_size"] += 1
            continue
        funnel["accepted"] += 1
        results.append({"scene": args.scene, "seed_view": camera.image_name, "class": name,
                        "members": grown.tolist(), "support_views": views,
                        "seed_points": int(len(members)), **evidence,
                        "pixel_area": area, "threshold": round(float(threshold), 4),
                        "radius_m": round(float(radius), 3)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scene": args.scene, "mode": args.mode,
                                       "candidates": results, "funnel": funnel},
                                      ensure_ascii=False), encoding="utf-8")
    print(f"{args.scene}: {len(results)} instances | funnel {funnel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
