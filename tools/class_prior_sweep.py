"""Sweep the class-naming settings and report accuracy on real instances.

Naming is now the bottleneck of the whole project: under the strict metric, 24 of the 28
correct instances are labelled with the wrong class. The pipeline fixes the fusion weights
(0.75 geometry / temperature 0.1 / frequency 0.5) and uses a plain mean prototype, but those
choices were never checked on *predicted* instances, only on clean ground-truth boxes.

This tool re-scores the same matched instances under several settings and reports top-1
accuracy, so a change is only made when it wins on data:

* geometry: truncated Gaussian vs full covariance;
* fusion weight ``w`` and semantic temperature ``T``;
* prototype: plain mean vs largest-3-D-component with trimmed mean.

    python tools/class_prior_sweep.py --predictions ../outputs/merged_a0 \
        --scenes ../scratch/scenes6f.json --gt ../outputs/gt --saga-root <scannet-saga> \
        --features saga_amg/contrastive_feature_point_cloud.ply \
        --priors configs/baseline/metric-priors-train-v2.json \
        --label-features ../label_features.npy --output ../outputs/class_sweep.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALIAS = {"socket": "power outlet", "switch": "light switch", "phone": "telephone"}
DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def principal_dims(points: np.ndarray) -> np.ndarray:
    centred = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ axes.T
    return np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]


def largest_component(points: np.ndarray, voxel: float = 0.05) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = np.floor(points / voxel).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    index = {tuple(cell): position for position, cell in enumerate(unique)}
    rows, cols = [], []
    for delta in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        for left, cell in enumerate(unique + np.asarray(delta)):
            right = index.get(tuple(cell))
            if right is not None:
                rows.append(left)
                cols.append(right)
    if not rows:
        return np.arange(len(points))
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(unique), len(unique)))
    _, assignment = connected_components(graph, directed=False)
    counts = np.bincount(assignment)
    best = int(counts.argmax())
    keep_cells = assignment == best
    return np.flatnonzero(keep_cells[inverse.reshape(-1)])


def trimmed_mean(features: np.ndarray, fraction: float = 0.1) -> np.ndarray:
    if len(features) <= 10:
        return features.mean(axis=0)
    median = np.median(features, axis=0)
    distance = np.linalg.norm(features - median, axis=1)
    keep = distance <= np.quantile(distance, 1.0 - fraction)
    return features[keep].mean(axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--features", default="saga_amg/contrastive_feature_point_cloud.ply")
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--label-features", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.class_posterior import gaussian_logpdf, load_fusion_priors
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy, normalize_label
    from tools.target_eval import _vertex_instance_classes
    from tools.scale_adaptive_cluster import normalize_rows, read_ply_features, FEATURE_PREFIX

    priors = load_fusion_priors(args.priors)
    table = normalize_rows(np.load(args.label_features))
    names = [str(name).lower() for name in priors.names]
    canonical = load_taxonomy().canonical_classes
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]

    items = []
    for scene in scenes:
        root = args.saga_root / scene
        prediction = args.predictions / scene / "output.json"
        if not prediction.is_file():
            continue
        labels = np.asarray(json.loads(prediction.read_text())["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        features = read_ply_features(root / args.features, FEATURE_PREFIX)
        features = normalize_rows(features)
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, canonical)

        pids, psizes = np.unique(labels[labels >= 0], return_counts=True)
        gids, gsizes = np.unique(truth[truth > 0], return_counts=True)
        if not (len(pids) and len(gids)):
            continue
        valid = (truth > 0) & (labels >= 0)
        gp = np.searchsorted(gids, truth[valid])
        pp = np.searchsorted(pids, labels[valid])
        counts = np.bincount(gp * len(pids) + pp,
                             minlength=len(gids) * len(pids)).reshape(len(gids), len(pids)).astype(float)
        iou = counts / (gsizes[:, None] + psizes[None, :] - counts + 1e-9)
        for row in range(len(gids)):
            best = int(np.argmax(iou[row]))
            if iou[row, best] < args.iou:
                continue
            truth_name = gt_classes.get(int(gids[row]))
            if truth_name is None:
                continue
            members = np.flatnonzero(labels == int(pids[best]))
            items.append({"points": xyz[members], "features": features[members],
                          "truth": truth_name})

    results = []
    for truncation in (False, True):
        for weight in (0.5, 0.65, 0.75, 0.85):
            for temperature in (0.05, 0.1, 0.2):
                for robust in (False, True):
                    correct = 0
                    for item in items:
                        points = item["points"]
                        if robust:
                            keep = largest_component(points)
                            points = points[keep]
                            prototype = trimmed_mean(item["features"][keep])
                        else:
                            prototype = item["features"].mean(axis=0)
                        prototype = prototype / max(np.linalg.norm(prototype), 1e-8)
                        dims = np.sort(principal_dims(points))[::-1]
                        log_dims = np.log(np.maximum(dims, 1e-4))
                        if truncation:
                            from category_priors.class_posterior import truncation_loglik
                            geometry = truncation_loglik(log_dims, priors)[priors.prior_columns]
                        else:
                            geometry = gaussian_logpdf(log_dims, priors.mean, priors.covariance)[
                                priors.prior_columns]
                        similarity = (table @ prototype)[priors.semantic_columns]
                        scores = (weight * geometry
                                  + (1.0 - weight) * similarity / max(temperature, 1e-6)
                                  + priors.frequency_power * priors.frequency)
                        passed = [name for name in names if name in canonical]
                        chosen = names[int(np.argmax(scores))]
                        truth_name = item["truth"]
                        if chosen == truth_name or ALIAS.get(chosen) == truth_name:
                            correct += 1
                    results.append({"truncation": truncation, "weight": weight,
                                    "temperature": temperature, "robust": bool(robust),
                                    "correct": correct, "n": len(items),
                                    "accuracy": round(correct / max(len(items), 1), 4)})
    results.sort(key=lambda row: -row["accuracy"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"instances": len(items), "results": results},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    for row in results[:6]:
        print(f"trunc={row['truncation']} w={row['weight']} T={row['temperature']} "
              f"robust={row['robust']}: {row['correct']}/{row['n']} ({row['accuracy']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
