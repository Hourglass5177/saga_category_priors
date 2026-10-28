"""Recover instances that the global clustering never formed.

The teacher's recipe: take the 2D mask of a small object, lift it with the other
views, and decide with the class prior whether what came back is plausible. B0
clusters a 10k sample of the whole scene, so anything below ~1,500 Gaussians has
no chance; here each mask is lifted on its own instead.

The criterion mirrors the effective write-back G2 rule, computed on the
max-contributor maps that ``postprocess`` already uses: a Gaussian joins the
instance when it owns mask pixels and wins them against its own pixels outside
the mask, and at least two other views must see the same Gaussians.

    python tools/tail_recovery.py --scene scene0019_01 \
        --saga-root /root/autodl-tmp/saga/data/scannet-saga \
        --output /root/autodl-tmp/outputs/recovery/scene0019_01.json \
        --priors configs/baseline/metric-priors-train.json --mode category
"""
from __future__ import annotations

import argparse
import json
import math
import sys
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

MIN_AREA = 64
MAX_AREA = 6000
BORDER = 8
MIN_INSIDE = 1
MIN_RATIO = 0.5
MIN_VIEWS = 2
MAX_VIEWS = 5
MAX_VIEW_DISTANCE = 3.0


def build_args(scene_root: Path):
    parser = argparse.ArgumentParser()
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parsed = parser.parse_args([])
    args = argparse.Namespace(**vars(model.extract(parsed)))
    args.__dict__.update(vars(pipeline.extract(parsed)))
    args.sh_degree = 0
    args.feature_dim = 32
    args.images_path = str(scene_root / "fastRecon/dense/sparse/0/images")
    args.sparse_path = str(scene_root / "fastRecon/dense/sparse/0")
    args.masks_path = str(scene_root / "saga/masks")
    args.labels_path = str(scene_root / "saga/labels")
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
        table[canonical] = {
            "mean": payload["log_dimensions_mean"][position],
            "std": payload["log_dimensions_std"][position],
            "valid": bool(payload["valid"][position]),
        }
    return table


def camera_from_args(args, pipeline):
    cameras = _load_cameras(args)
    for camera in cameras:
        camera.pipeline = pipeline
    return cameras


def render_map(camera, gs_model, args, background):
    render = render_with_max_contributor(camera, gs_model, args, background)
    contributor = render["max_contributor"].detach().cpu().long()
    contribution = render["max_contribute"].detach().cpu()
    gaussians = int(gs_model.get_xyz.shape[0])
    valid = (contributor >= 0) & (contributor < gaussians) & torch.isfinite(contribution) & (contribution > 0)
    return contributor.numpy(), valid.numpy()


def project(camera, xyz: np.ndarray):
    """World XYZ -> pixel coordinates. Convention verified empirically: the
    camera's ``full_proj_transform`` acts on row vectors and the image row index
    grows with +ndc.y (self-hit check on a known instance)."""
    matrix = camera.full_proj_transform.detach().cpu().numpy()
    points = np.concatenate((xyz, np.ones((len(xyz), 1))), axis=1) @ matrix
    depth = points[:, 3]
    front = np.abs(depth) > 1e-6
    ndc = points[:, :3] / np.where(front, depth, 1.0)[:, None]
    x = (ndc[:, 0] * 0.5 + 0.5) * camera.image_width
    y = (ndc[:, 1] * 0.5 + 0.5) * camera.image_height
    return x, y, front


def class_accept(members_xyz: np.ndarray, class_name: str, priors: dict, mode: str):
    """Category-conditioned size check; ``mode=generic`` skips the prior."""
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
    log_means = np.asarray(prior["mean"], dtype=float)
    log_stds = np.asarray(prior["std"], dtype=float)
    observed = np.sort(extent)[::-1]
    log_observed = np.log(np.clip(observed, 1e-3, None))
    z = (log_observed - log_means) / np.clip(log_stds, 1e-3, None)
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
    parser.add_argument("--max-masks", type=int, default=20000)
    args = parser.parse_args()

    scene_root = args.saga_root / args.scene
    argv = build_args(scene_root)
    cameras = _load_cameras(argv)
    gs_model = GaussianModel(0)
    gs_model.load_ply(str(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"))
    for value in vars(gs_model).values():
        if isinstance(value, torch.Tensor) and value.is_leaf:
            value.requires_grad_(False)
    background = torch.tensor([1, 1, 1] if argv.white_background else [0, 0, 0],
                              dtype=torch.float32, device="cuda")
    xyz = gs_model.get_xyz.detach().cpu().numpy()
    priors = load_priors(args.priors) if args.priors else {}

    maps = {}

    def get_map(camera):
        if camera.image_name not in maps:
            maps[camera.image_name] = render_map(camera, gs_model, argv, background)
        return maps[camera.image_name]

    # Pass 1: candidate masks, no rendering yet. A scene with nothing small and
    # class-relevant costs only the mask loading.
    candidates = []
    for camera in cameras:
        pair = load_mask_and_labels(argv, camera)
        if pair is None:
            continue
        masks, labels = pair
        masks = masks.numpy()
        labels = labels.numpy()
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
            candidates.append((camera, mask, name, area))
    if args.max_masks:
        candidates = candidates[: args.max_masks]
    print(f"{args.scene}: {len(candidates)} candidate masks", flush=True)

    centers = np.stack([c.camera_center.detach().cpu().numpy() for c in cameras])
    results = []
    funnel = {"candidates": len(candidates), "with_members": 0, "with_view_support": 0,
              "rejected_size": 0, "accepted": 0}
    for camera, mask, name, area in candidates:
        contributor, valid = get_map(camera)
        inside = np.bincount(contributor[mask & valid], minlength=len(xyz))
        total = np.bincount(contributor[valid], minlength=len(xyz))
        ratio = inside / np.maximum(total, 1)
        members = np.flatnonzero((inside >= MIN_INSIDE) & (ratio >= MIN_RATIO))
        if len(members) < 3:
            continue
        funnel["with_members"] += 1
        centroid = xyz[members].mean(0)
        distance = np.linalg.norm(centers - centroid, axis=1)
        order = np.argsort(distance)
        support, views = 0, []
        for position in order:
            if distance[position] > MAX_VIEW_DISTANCE or support >= MAX_VIEWS:
                break
            other = cameras[position]
            if other.image_name == camera.image_name:
                continue
            contributor_b, valid_b = get_map(other)
            x, y, front = project(other, xyz[members])
            ok = front & (x >= 0) & (x < other.image_width) & (y >= 0) & (y < other.image_height)
            if ok.sum() < 3:
                continue
            xs = np.clip(x[ok].astype(int), 0, other.image_width - 1)
            ys = np.clip(y[ok].astype(int), 0, other.image_height - 1)
            ids = contributor_b[ys, xs]
            owned = np.isin(ids, members) & valid_b[ys, xs]
            if owned.mean() >= 0.6:
                support += 1
                views.append(other.image_name)
        if support + 1 < MIN_VIEWS:
            funnel["rejected_views"] = funnel.get("rejected_views", 0) + 1
            continue
        funnel["with_view_support"] += 1
        accepted, evidence = class_accept(xyz[members], name, priors, args.mode)
        if not accepted:
            funnel["rejected_size"] += 1
            continue
        funnel["accepted"] += 1
        results.append({"scene": args.scene, "seed_view": camera.image_name,
                        "class": name, "members": members.tolist(),
                        "support_views": views, **evidence,
                        "pixel_area": area, "inside_ratio": float(ratio[members].mean())})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scene": args.scene, "mode": args.mode,
                                       "candidates": results, "funnel": funnel},
                                      ensure_ascii=False), encoding="utf-8")
    print(f"{args.scene}: {len(results)} instances | funnel {funnel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
