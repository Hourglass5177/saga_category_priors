"""Ask whether a ten-times larger clustering sample recovers the tail.

`postprocess.py` caps the sample at 10k because it builds an N x N precomputed
distance matrix. The shell test showed the instance features do separate a tail
object from the surface around it (AUC 0.876), and at 10k such an object receives
only ~6 points, below ``min_cluster_size=10``. So the open question is purely
quantitative: **does the same clustering, run on 100k points, recover the objects
that 10k loses?**

This tool answers it offline, without touching the pipeline. It runs two
clusterings on the same scene:

* ``small`` -- the current scheme: 10k uniform points, features and unit-cube
  positions normalised by their maximum, 0.5/0.5 linear hybrid, HDBSCAN with a
  precomputed matrix;
* ``large`` -- 100k points, the two blocks scaled to unit median distance and
  concatenated with the same 0.5/0.5 weights, HDBSCAN with euclidean metric.

and scores every ground-truth instance by the best IoU reached by any cluster
(measured inside the sampled subset).

    python tools/cluster_big_sample.py --scene scene0100_00 --samples 10000 100000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_scene(scene: str, saga_root: Path, gt_root: Path):
    import torch
    import torch.nn.functional as F
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.geometry import unit_cube_coordinates
    from scene.gaussian_model_ff import FeatureGaussianModel

    root = saga_root / scene
    model = FeatureGaussianModel(32, 32)
    model.load_ply(str(root / "saga/contrastive_feature_point_cloud.ply"))
    features = F.normalize(model.get_point_features.detach().cpu().float(), dim=-1).numpy()
    xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    coords, ground = load_ground_truth_npz(gt_root / f"{scene}.npz", scene)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    gaussian_gt = np.zeros(len(xyz), dtype=np.int64)
    gaussian_gt[mapped] = ground.instance[nearest[mapped]]
    return features, unit_cube_coordinates(xyz), gaussian_gt


def scale_block(block: np.ndarray, seed: int = 0) -> np.ndarray:
    """Divide by the median pairwise distance on a subsample so both blocks compare."""
    rng = np.random.default_rng(seed)
    take = min(2000, len(block))
    sample = block[rng.choice(len(block), take, replace=False)]
    diff = sample[:, None, :] - sample[None, :, :]
    median = float(np.median(np.linalg.norm(diff, axis=-1)))
    return block / max(median, 1e-6)


def cluster_small(features, xyz, count, min_size, seed):
    """The current scheme: linear hybrid on max-normalised distances, precomputed."""
    from hdbscan import HDBSCAN

    rng = np.random.default_rng(seed)
    index = rng.choice(len(features), count, replace=False)
    f = features[index]
    x = xyz[index]
    from sklearn.metrics import pairwise_distances

    fd = pairwise_distances(f, metric="cosine")
    sd = pairwise_distances(x, metric="euclidean")
    fd = fd / max(fd.max(), 1e-8)
    sd = sd / max(sd.max(), 1e-8)
    hybrid = 0.5 * fd + 0.5 * sd
    labels = HDBSCAN(min_cluster_size=min_size, min_samples=min_size,
                     cluster_selection_epsilon=0.01, allow_single_cluster=False,
                     metric="precomputed").fit_predict(hybrid)
    return index, labels


def cluster_large(features, xyz, count, min_size, seed, weight=0.5):
    """The proposed scheme: scaled concatenation, euclidean, no N x N matrix."""
    from hdbscan import HDBSCAN

    rng = np.random.default_rng(seed)
    index = rng.choice(len(features), count, replace=False)
    f = scale_block(features[index], seed) * np.sqrt(weight)
    x = scale_block(xyz[index], seed) * np.sqrt(1.0 - weight)
    data = np.concatenate([f, x], axis=1).astype(np.float32)
    labels = HDBSCAN(min_cluster_size=min_size, min_samples=min_size,
                     metric="euclidean", allow_single_cluster=False,
                     core_dist_n_jobs=8).fit_predict(data)
    return index, labels


def score_sampled(index, labels, gaussian_gt, min_support: int):
    """Best cluster IoU for every GT instance that has enough sampled points."""
    truth = gaussian_gt[index]
    rows = []
    for instance in sorted(int(v) for v in np.unique(truth) if v > 0):
        own = truth == instance
        if int(own.sum()) < min_support:
            continue
        values, counts = np.unique(labels[own], return_counts=True)
        keep = values >= 0
        best = 0.0
        for value, hit in zip(values[keep], counts[keep]):
            size = int((labels == value).sum())
            best = max(best, hit / (int(own.sum()) + size - hit))
        rows.append({"instance": instance, "sampled": int(own.sum()), "iou": round(float(best), 3)})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/root/autodl-tmp/outputs/b0-20261029/gt"))
    parser.add_argument("--small", type=int, default=10000)
    parser.add_argument("--large", type=int, default=100000)
    parser.add_argument("--min-size", type=int, default=10)
    parser.add_argument("--feature-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    features, xyz, gaussian_gt = load_scene(args.scene, args.saga_root, args.gt)
    payload = {"scene": args.scene, "gaussians": int(len(features))}
    for name, function, count in (("small", cluster_small, args.small),
                                  ("large", cluster_large, args.large)):
        began = time.time()
        if function is cluster_large:
            index, labels = function(features, xyz, count, args.min_size, args.seed, args.feature_weight)
        else:
            index, labels = function(features, xyz, count, args.min_size, args.seed)
        clusters = [value for value in np.unique(labels) if value >= 0]
        rows = score_sampled(index, labels, gaussian_gt, min_support=5)
        hit = sum(1 for row in rows if row["iou"] >= 0.25)
        noise = float((labels < 0).mean())
        payload[name] = {"clusters": len(clusters), "noise_fraction": round(noise, 3),
                         "gt_scored": len(rows), "gt_hit25": hit,
                         "seconds": round(time.time() - began, 1), "rows": rows}
        print(f"{name}: n={count} clusters={len(clusters)} noise={noise:.0%} "
              f"GT hit@0.25={hit}/{len(rows)} ({time.time()-began:.0f}s)", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
