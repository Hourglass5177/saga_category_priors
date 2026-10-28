"""Re-observe category candidates at the class's own scale, then form instances.

Two things differ from the mask-driven attempt (``tail_recovery.py``):

* **The trigger is the category head, not the detector.** Per-Gaussian semantic
  features give a similarity to every SAGA class; Gaussians above a
  scene-calibrated quantile for a class are clustered spatially, and each cluster
  is a place the model itself believes holds that class. This does not depend on
  a 2D mask existing at all.
* **The observation is re-taken at the class's scale.** A crop whose side follows
  ``1.5 * focal * class diagonal / depth`` is fed to SAM with a point prompt at
  the cluster, which is the teacher's 9-10 advice ("放大后 attention 会好一点"),
  taken from the September ``prior_crop`` implementation.

Members are then lifted with the same max-contributor rule as the effective
write-back and accepted against the class's metric size distribution.

    python tools/tail_reobserve.py --scene scene0019_01 \
        --saga-root /root/autodl-tmp/saga/data/scannet-saga \
        --sam-checkpoint /root/autodl-tmp/models/sam_vit_h_4b8939.pth \
        --output /root/autodl-tmp/outputs/reobserve/scene0019_01.json \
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
from category_priors.crop_geometry import box_crop, prior_side  # noqa: E402
from gaussian_renderer import render_with_max_contributor  # noqa: E402
from postprocess import DEFAULT_CLASSES, _load_cameras  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from scene.gaussian_model_ff import FeatureGaussianModel  # noqa: E402

MIN_CLUSTER = 20
MAX_CLUSTERS_PER_CLASS = 12
SIM_QUANTILE = 0.995
BORDER = 8
MAP_CACHE = 4
MIN_INSIDE = 1
MIN_RATIO = 0.5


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
    args.label_features_path = str(scene_root / "saga/labels/label_features.pt")
    args.contrastive_feature_point_cloud_path = str(scene_root / "saga/contrastive_feature_point_cloud.ply")
    args.white_background = False
    args.classes = list(DEFAULT_CLASSES)
    return args


def load_priors(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    taxonomy = json.loads((ROOT / "category_priors/default_taxonomy.json").read_text(encoding="utf-8"))
    inverse = {canonical.lower(): raw for raw, canonical in
               taxonomy["dataset_mappings"]["scannet200"].items()}
    index = {name.lower(): position for position, name in enumerate(payload["class_names"])}
    table = {}
    for canonical, raw in inverse.items():
        position = index.get(raw)
        if position is None:
            continue
        mean = np.asarray(payload["log_dimensions_mean"][position], dtype=float)
        std = np.asarray(payload["log_dimensions_std"][position], dtype=float)
        table[canonical] = {"mean": mean, "std": std,
                            "diagonal_m": float(np.linalg.norm(np.exp(mean))),
                            "radius_m": float(np.exp(np.max(mean + 1.2816 * std))),
                            "voxel_m": float(np.exp(np.max(mean)) / 3.0),
                            "valid": bool(payload["valid"][position])}
    return table


def cluster_voxels(xyz: np.ndarray, index: np.ndarray, voxel: float, minimum: int):
    """Connected components over a voxel grid; cheap 3-D clustering without a model."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(index) < minimum:
        return []
    cells = np.floor(xyz[index] / max(voxel, 1e-3)).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    lookup = {tuple(cell): position for position, cell in enumerate(unique)}
    rows, cols = [], []
    for position, cell in enumerate(unique):
        for offset in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            other = (cell[0] + offset[0], cell[1] + offset[1], cell[2] + offset[2])
            neighbour = lookup.get(other)
            if neighbour is not None:
                rows.extend((position, neighbour))
                cols.extend((neighbour, position))
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)),
                       shape=(len(unique), len(unique)))
    _, labels = connected_components(graph, directed=False)
    groups = []
    for label in range(int(labels.max()) + 1):
        mask = labels[inverse] == label
        if int(mask.sum()) >= minimum:
            groups.append(index[mask])
    groups.sort(key=len, reverse=True)
    return groups


def render_map(camera, gs_model, args, background):
    render = render_with_max_contributor(camera, gs_model, args, background)
    contributor = render["max_contributor"].detach().cpu().long()
    contribution = render["max_contribute"].detach().cpu()
    total = int(gs_model.get_xyz.shape[0])
    valid = ((contributor >= 0) & (contributor < total)
             & torch.isfinite(contribution) & (contribution > 0))
    return contributor.numpy(), valid.numpy()


def project(camera, xyz: np.ndarray):
    matrix = camera.full_proj_transform.detach().cpu().numpy()
    points = np.concatenate((xyz, np.ones((len(xyz), 1))), axis=1) @ matrix
    depth = points[:, 3]
    front = np.abs(depth) > 1e-6
    ndc = points[:, :3] / np.where(front, depth, 1.0)[:, None]
    return ((ndc[:, 0] * 0.5 + 0.5) * camera.image_width,
            (ndc[:, 1] * 0.5 + 0.5) * camera.image_height, front)


def depth_of(camera, xyz: np.ndarray) -> np.ndarray:
    matrix = camera.world_view_transform.detach().cpu().numpy()
    points = np.concatenate((xyz, np.ones((len(xyz), 1))), axis=1) @ matrix
    return np.abs(points[:, 2])


def size_accept(points_xyz: np.ndarray, name: str, priors: dict, mode: str):
    if len(points_xyz) < 3:
        return False, {"reason": "fewer_than_three"}
    extent = points_xyz.max(0) - points_xyz.min(0)
    diagonal = float(np.linalg.norm(extent))
    evidence = {"bbox_diag_m": round(diagonal, 4), "points": int(len(points_xyz))}
    if mode != "category" or not priors.get(name, {}).get("valid"):
        return True, evidence
    prior = priors[name]
    z = (np.log(np.clip(np.sort(extent)[::-1], 1e-3, None)) - prior["mean"]) / np.clip(prior["std"], 1e-3, None)
    outside = int(np.sum(np.abs(z) > 2.0))
    evidence.update(z_score=[round(float(v), 2) for v in z], outside_axes=outside)
    return outside <= 1, evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--priors", type=Path)
    parser.add_argument("--mode", choices=("generic", "category"), default="category")
    parser.add_argument("--classes", nargs="+", default=None, help="restrict to these classes")
    args = parser.parse_args()

    from segment_anything import SamPredictor, sam_model_registry
    from PIL import Image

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
    xyz = gs_model.get_xyz.detach().cpu().numpy()
    semantic = F.normalize(features.get_point_semantic_features.detach().cpu().float(), dim=-1).numpy()
    text = F.normalize(torch.as_tensor(
        torch.load(argv.label_features_path, map_location="cpu")).float(), dim=-1).numpy()
    class_index = {name: position for position, name in enumerate(DEFAULT_CLASSES)}
    priors = load_priors(args.priors) if args.priors else {}
    background = torch.zeros(3, dtype=torch.float32, device="cuda")

    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).to("cuda")
    predictor = SamPredictor(sam)

    images: OrderedDict = OrderedDict()

    def load_rgb(camera):
        if camera.image_name in images:
            images.move_to_end(camera.image_name)
            return images[camera.image_name]
        tensor = camera.original_image.detach().permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(tensor * 255.0, 0, 255).round().astype(np.uint8)
        images[camera.image_name] = rgb
        while len(images) > MAP_CACHE:
            images.popitem(last=False)
        return rgb

    maps: OrderedDict = OrderedDict()

    def get_map(camera):
        if camera.image_name in maps:
            maps.move_to_end(camera.image_name)
            return maps[camera.image_name]
        maps[camera.image_name] = render_map(camera, gs_model, argv, background)
        while len(maps) > MAP_CACHE:
            maps.popitem(last=False)
        return maps[camera.image_name]

    wanted = args.classes or [c for c in SAGA20_CLASSES]
    funnel = {"classes": 0, "clusters": 0, "sam_masks": 0, "with_members": 0,
              "with_views": 0, "rejected_size": 0, "accepted": 0}
    results = []
    for name in wanted:
        if name not in class_index:
            continue
        prior = priors.get(name, {})
        similarity = semantic @ text[class_index[name]]
        threshold = float(np.quantile(similarity, SIM_QUANTILE)) if args.mode == "category" else 0.5
        selected = np.flatnonzero(similarity >= threshold)
        if len(selected) < MIN_CLUSTER:
            continue
        funnel["classes"] += 1
        voxel = prior.get("voxel_m", 0.05) if (args.mode == "category" and prior) else 0.05
        clusters = cluster_voxels(xyz, selected, voxel, MIN_CLUSTER)[:MAX_CLUSTERS_PER_CLASS]
        for cluster in clusters:
            funnel["clusters"] += 1
            centre = xyz[cluster].mean(0)
            diagonal = prior.get("diagonal_m") if args.mode == "category" else None
            best = None
            for camera in sorted(cameras, key=lambda c: float(np.linalg.norm(c.camera_center.detach().cpu().numpy() - centre))):
                x, y, front = project(camera, xyz[cluster])
                ok = front & (x >= 0) & (x < camera.image_width) & (y >= 0) & (y < camera.image_height)
                if ok.mean() < 0.6 or ok.sum() < MIN_CLUSTER // 2:
                    continue
                x0, x1 = float(x[ok].min()), float(x[ok].max())
                y0, y1 = float(y[ok].min()), float(y[ok].max())
                if (min(x0, y0) < BORDER or max(x1, y1) > max(camera.image_width, camera.image_height) - BORDER):
                    continue
                area = (x1 - x0) * (y1 - y0)
                if best is None or area > best[0]:
                    best = (area, camera, (x0, y0, x1, y1), (float(np.median(x[ok])), float(np.median(y[ok]))))
            if best is None:
                continue
            _, camera, box, point = best
            focal = camera.image_width / (2 * np.tan(camera.FoVx / 2))
            depth = float(np.median(depth_of(camera, xyz[cluster])))
            if diagonal is None:
                diagonal = float(np.linalg.norm(xyz[cluster].max(0) - xyz[cluster].min(0)))
            side = prior_side(focal, diagonal, depth)
            crop = box_crop((camera.image_height, camera.image_width), box, side)
            rgb = load_rgb(camera)
            crop_rgb, valid = crop.extract(rgb)
            predictor.set_image(crop_rgb)
            point_crop = crop.image_to_crop_points([point])
            prompt_box = crop.image_to_crop_box(box, clip=True)
            masks, scores, _ = predictor.predict(
                point_coords=point_crop, point_labels=np.array([1]),
                box=np.asarray(prompt_box), multimask_output=True)
            funnel["sam_masks"] += 1
            pick, pick_score = None, -1.0
            for mask, score in zip(masks, scores):
                area = int(mask.sum())
                if area < 16 or area > 0.6 * mask.size:
                    continue
                if float(score) > pick_score:
                    pick, pick_score = mask, float(score)
            if pick is None:
                continue
            full_mask = crop.mask_to_image(pick)
            contributor, usable = get_map(camera)
            inside = np.bincount(contributor[full_mask & usable], minlength=len(xyz))
            total = np.bincount(contributor[usable], minlength=len(xyz))
            ratio = inside / np.maximum(total, 1)
            members = np.flatnonzero((inside >= MIN_INSIDE) & (ratio >= MIN_RATIO))
            if len(members) < 3:
                continue
            funnel["with_members"] += 1
            support = 0
            for other in cameras:
                if other.image_name == camera.image_name:
                    continue
                ox, oy, ofront = project(other, xyz[members])
                ok = ofront & (ox >= 0) & (ox < other.image_width) & (oy >= 0) & (oy < other.image_height)
                if ok.sum() < 3:
                    continue
                xs = np.clip(ox[ok].astype(int), 0, other.image_width - 1)
                ys = np.clip(oy[ok].astype(int), 0, other.image_height - 1)
                contributor_b, usable_b = get_map(other)
                owned = np.isin(contributor_b[ys, xs], members) & usable_b[ys, xs]
                if owned.mean() >= 0.6:
                    support += 1
                    break
            if not support:
                continue
            funnel["with_views"] += 1
            accepted, evidence = size_accept(xyz[members], name, priors, args.mode)
            if not accepted:
                funnel["rejected_size"] += 1
                continue
            funnel["accepted"] += 1
            results.append({"scene": args.scene, "seed_view": camera.image_name, "class": name,
                            "members": members.tolist(), "support_views": 1,
                            "sam_score": round(pick_score, 4), "crop_side": int(crop.width),
                            "cluster_points": int(len(cluster)), "pixel_area": int(pick.sum()), **evidence})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scene": args.scene, "mode": args.mode,
                                       "candidates": results, "funnel": funnel},
                                      ensure_ascii=False), encoding="utf-8")
    print(f"{args.scene}: {len(results)} instances | funnel {funnel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
