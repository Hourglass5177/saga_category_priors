"""Grow a 3-D instance out of SAM-V masks, with the class's metric size as the bound.

SAM-V already returns the same instance on every frame, so the masks carry a real
geometric constraint: a Gaussian that projects inside the mask on several views
and sits at the object's depth is (probably) part of it. The old rule -- "owns
most of its pixels inside the mask" -- only ever collected the visible surface, so
a tighter mask produced a thinner instance. This tool replaces that rule:

1. **Seeds** = Gaussians projecting inside the mask on at least ``--min-views``
   views *and* within a depth band around the mask's own surface (the depth band
   comes from the Gaussians that own the mask, so no ground truth is involved).
2. **Growth** = breadth-first on the k-nearest-neighbour graph, accepting only
   Gaussians inside a sphere whose radius is the class's 90th-percentile metric
   diagonal times ``--radius-scale``. That sphere is the category prior doing the
   work the pixel-ownership rule used to do badly.

Scoring is unchanged: union of the grown set against the GT instance's Gaussians.

    python tools/grow_from_masks.py --masks <dir> --coverage mask-coverage.json \
        --saga-root ... --gt ... --priors configs/baseline/metric-priors-train.json \
        --output grow.json --min-views 2 --radius-scale 1.0
"""
from __future__ import annotations

import argparse
import math
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from category_priors.evaluator import load_ground_truth_npz  # noqa: E402
from postprocess import _load_cameras  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from tail_recovery import build_args, load_priors, project, render_map  # noqa: E402


def depth_of(camera, xyz: np.ndarray) -> np.ndarray:
    matrix = camera.world_view_transform.detach().cpu().numpy()
    points = np.concatenate((xyz, np.ones((len(xyz), 1))), axis=1) @ matrix
    return np.abs(points[:, 2])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--priors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-mode", choices=("ownership", "projection"), default="ownership")
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--seed-votes", type=int, default=1, help="frames a Gaussian must own the mask in")
    parser.add_argument("--adaptive-seeds", action="store_true", help="relax the vote requirement when few frames are usable")
    parser.add_argument("--radius-scale", type=float, default=1.0)
    parser.add_argument("--depth-scale", type=float, default=3.0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--neighbours", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    priors = load_priors(args.priors)
    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    rows = coverage["rows"]
    if args.limit:
        rows = rows[: args.limit]
    by_scene = {}
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row)

    results = []
    for scene, items in by_scene.items():
        scene_root = args.saga_root / scene
        argv = build_args(scene_root)
        cameras = {camera.image_name: camera for camera in _load_cameras(argv)}
        gs_model = GaussianModel(0)
        gs_model.load_ply(str(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"))
        for value in vars(gs_model).values():
            if isinstance(value, torch.Tensor) and value.is_leaf:
                value.requires_grad_(False)
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        xyz = gs_model.get_xyz.detach().cpu().numpy()
        tree = cKDTree(xyz)
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        # Gaussian -> nearest ground-truth vertex (tree over the vertices, queried
        # with the Gaussians). This is the convention the rest of the evaluation
        # uses; swapping the two trees silently indexes the wrong array.
        vertex_tree = cKDTree(coords)
        distance, nearest = vertex_tree.query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        gaussian_gt = np.zeros(len(xyz), dtype=np.int64)
        gaussian_gt[mapped] = ground.instance[nearest[mapped]]
        cache: OrderedDict = OrderedDict()

        def get_map(camera):
            if camera.image_name in cache:
                cache.move_to_end(camera.image_name)
                return cache[camera.image_name]
            cache[camera.image_name] = render_map(camera, gs_model, argv, background)
            while len(cache) > 4:
                cache.popitem(last=False)
            return cache[camera.image_name]

        for item in items:
            mask_path = args.masks / f"{scene}__{item['instance']}.npz"
            if not mask_path.is_file():
                results.append({**item, "status": "no_masks"})
                continue
            payload = np.load(mask_path, allow_pickle=True)
            frames = [str(name) for name in payload["frames"]]
            masks = payload["masks"]
            prior = priors.get(item["class_name"], {})
            if not prior:
                results.append({**item, "status": "no_prior"})
                continue
            extent = float(np.linalg.norm(np.exp(prior["mean"])))
            radius = prior["radius_m"] * args.radius_scale
            depth_band = args.depth_scale * extent
            votes = np.zeros(len(xyz), dtype=np.int16)
            used = 0
            for name, mask in zip(frames, masks):
                camera = cameras.get(name)
                if camera is None:
                    continue
                x, y, front = project(camera, xyz)
                ok = (front & (x >= 0) & (x < camera.image_width)
                      & (y >= 0) & (y < camera.image_height))
                if not ok.any():
                    continue
                xs = np.clip(x.astype(int), 0, camera.image_width - 1)
                ys = np.clip(y.astype(int), 0, camera.image_height - 1)
                inside = ok & mask[ys, xs]
                if not inside.any():
                    continue
                contributor, usable = get_map(camera)
                owned = np.bincount(contributor[mask & usable], minlength=len(xyz))
                total = np.bincount(contributor[usable], minlength=len(xyz))
                ratio = owned / np.maximum(total, 1)
                owners = np.flatnonzero((owned >= 1) & (ratio >= 0.5))
                if len(owners) < 3:
                    continue
                if args.seed_mode == "ownership":
                    votes[owners] += 1
                else:
                    anchor = float(np.median(depth_of(camera, xyz[owners])))
                    depth = depth_of(camera, xyz)
                    inside &= np.abs(depth - anchor) <= depth_band
                    votes += inside.astype(np.int16)
                used += 1
            if used < args.min_views:
                results.append({**item, "status": "too_few_views", "views": used})
                continue
            need = args.seed_votes if args.seed_mode == "ownership" else args.min_views
            if args.adaptive_seeds and args.seed_mode == "ownership":
                need = min(need, max(2, used - 2))
            seeds = np.flatnonzero(votes >= need)
            if len(seeds) < 5:
                results.append({**item, "status": "no_seeds", "views": used,
                                "seeds": int(len(seeds))})
                continue
            centre = np.median(xyz[seeds], axis=0)
            selected = set(int(v) for v in seeds)
            frontier = seeds
            for _ in range(args.rounds):
                if not len(frontier):
                    break
                _, neighbours = tree.query(xyz[frontier], k=args.neighbours + 1, workers=-1)
                candidate = np.unique(neighbours.reshape(-1))
                candidate = candidate[np.linalg.norm(xyz[candidate] - centre, axis=1) <= radius]
                fresh = np.asarray([c for c in candidate if int(c) not in selected], dtype=np.int64)
                if not len(fresh):
                    break
                selected.update(int(v) for v in fresh)
                frontier = fresh
            grown = np.asarray(sorted(selected), dtype=np.int64)
            truth = np.flatnonzero(gaussian_gt == item["instance"])
            intersection = np.intersect1d(grown, truth).size
            union = np.union1d(grown, truth).size
            truth_seed = np.intersect1d(seeds, np.flatnonzero(gaussian_gt == item["instance"])).size
            span = xyz[grown].max(0) - xyz[grown].min(0)
            diagonal = float(np.linalg.norm(span))
            spread = float(np.exp(prior["mean"]).mean())
            z_extent = abs(math.log(max(diagonal, 1e-4)) - math.log(max(spread, 1e-4))) / max(float(prior["std"].mean()), 1e-3)
            results.append({**item, "status": "ok", "views": used, "seeds": int(len(seeds)),
                            "seed_precision": round(float(truth_seed) / max(len(seeds), 1), 3),
                            "diag_m": round(diagonal, 3), "z_extent": round(z_extent, 2),
                            "members": int(len(grown)),
                            "iou": round(float(intersection) / max(union, 1), 4),
                            "radius_m": round(radius, 3)})
        print(f"{scene}: {len(items)} instances", flush=True)

    done = [row for row in results if row["status"] == "ok"]
    payload = {"min_views": args.min_views, "radius_scale": args.radius_scale,
               "targets": len(results), "ok": len(done),
               "hit25": sum(1 for row in done if row["iou"] >= 0.25),
               "hit50": sum(1 for row in done if row["iou"] >= 0.50),
               "median": float(np.median([row["iou"] for row in done])) if done else 0.0,
               "rows": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("targets", "ok", "hit25", "hit50", "median")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
