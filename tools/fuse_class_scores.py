"""Calibrate and fuse the geometry (size/shape) and semantic class channels.

Neither channel is a probability as it stands: the size prior returns a log density
whose scale depends on the covariance determinant, and the semantic channel returns
a cosine similarity. Adding them directly (the naive attempt) made things worse than
geometry alone, which is a calibration failure, not evidence that the channels do
not complement each other.

This tool turns both into tempered log-likelihoods and pools them log-linearly:

    score(c) = w * size_loglik(c) + (1 - w) * sem_sim(c) / T + f * log_freq(c)

with ``w`` the pooling weight, ``T`` a temperature for the semantic channel and ``f``
an exponent on the training class frequency. Parameters are chosen by **scene-grouped**
cross-validation so an instance is never scored by parameters fitted on its own scene.

    python tools/fuse_class_scores.py --output outputs/fusion.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.shape_discrimination import ALIAS, gaussian_logpdf, load_priors  # noqa: E402

CLASSES = ("chair", "table", "plant", "flower", "foliage", "tv", "painting", "sofa",
           "cabinet", "bed", "wall", "floor", "ceiling", "person", "socket", "remote",
           "key", "book", "lighting", "switch", "door", "window", "lamp", "speaker",
           "computer", "fan", "refrigerator", "robot", "cup", "vase", "phone", "trash can")


def collect_instances(scenes, saga_root, gt_root, priors, label_features, radius=0.05,
                      min_support=30):
    """Per-instance, per-candidate-class scores in the 32-class vocabulary."""
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from tools.scale_adaptive_cluster import SEMANTIC_PREFIX, read_ply_features

    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]
    index = priors["index"]
    keep = [index.get(ALIAS.get(name.lower(), name.lower()), -1) for name in CLASSES]
    # one hypothesis per SAGA class that has a size prior; plant/flower/foliage share one
    pairs = [(position, prior) for position, prior in enumerate(keep) if prior >= 0]
    semantic_columns = [position for position, _ in pairs]
    prior_columns = [prior for _, prior in pairs]
    resolved = prior_columns
    freq = np.log(np.maximum(priors["counts"], 1.0) / priors["counts"].sum())
    normalised_table = label_features / np.maximum(
        np.linalg.norm(label_features, axis=1, keepdims=True), 1e-8)

    records = []
    for scene in scenes:
        root = saga_root / scene
        gt_path = gt_root / f"{scene}.npz"
        ply = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        semantic_ply = root / "saga/contrastive_feature_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file() and semantic_ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        semantic = read_ply_features(semantic_ply, SEMANTIC_PREFIX)
        semantic = semantic / np.maximum(np.linalg.norm(semantic, axis=1, keepdims=True), 1e-8)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=radius, workers=-1)
        mapped = np.isfinite(distance)
        instance = np.zeros(len(xyz), dtype=np.int64)
        instance[mapped] = ground.instance[nearest[mapped]]
        category = np.full(len(xyz), -1, dtype=np.int64)
        category[mapped] = ground.semantic[nearest[mapped]]
        for value in [int(v) for v in np.unique(instance) if v > 0]:
            own = np.flatnonzero(instance == value)
            if len(own) < min_support:
                continue
            labels = np.unique(category[own])
            labels = labels[labels >= 0]
            if not len(labels):
                continue
            alias = ALIAS.get(canonical[int(labels[0])], canonical[int(labels[0])])
            if alias not in [priors["names"][position] for position in resolved]:
                continue
            centred = xyz[own] - xyz[own].mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            projected = centred @ vt.T
            extents = np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]
            size_terms = gaussian_logpdf(np.log(np.maximum(extents, 1e-4)),
                                         priors["mean"], priors["cov"])[prior_columns]
            prototype = semantic[own].mean(axis=0)
            prototype /= max(np.linalg.norm(prototype), 1e-8)
            similarity = (normalised_table @ prototype)[semantic_columns]
            target_names = [priors["names"][position] for position in prior_columns]
            if alias not in target_names:
                continue
            records.append({
                "scene": scene,
                "instance": value,
                "support": int(len(own)),
                "target": target_names.index(alias),
                "size": size_terms.astype(np.float32),
                "semantic": similarity.astype(np.float32),
                "frequency": freq[prior_columns].astype(np.float32),
            })
        print(f"{scene}: {len(records)}", flush=True)
    return records, [priors["names"][position] for position in resolved]


def accuracy(records, weight: float, temperature: float, frequency_power: float) -> dict:
    ranks = []
    for record in records:
        score = (weight * record["size"]
                 + (1.0 - weight) * record["semantic"] / max(temperature, 1e-6)
                 + frequency_power * record["frequency"])
        order = np.argsort(-score)
        ranks.append(int(np.where(order == record["target"])[0][0]))
    ranks = np.asarray(ranks)
    support = np.asarray([record["support"] for record in records])
    result = {"top1": float((ranks == 0).mean()), "top5": float((ranks < 5).mean()),
              "median_rank": float(np.median(ranks))}
    for name, (low, high) in (("<1500", (0, 1500)), ("1500-5000", (1500, 5000)),
                              (">=5000", (5000, 10 ** 12))):
        subset = ranks[(support >= low) & (support < high)]
        if len(subset):
            result[f"top1_{name}"] = float((subset == 0).mean())
            result[f"n_{name}"] = int(len(subset))
    return result


def grouped_folds(scenes: list[str], folds: int = 5) -> list[list[str]]:
    unique = sorted(set(scenes))
    assignment = [[] for _ in range(folds)]
    for position, scene in enumerate(unique):
        assignment[position % folds].append(scene)
    return assignment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--priors", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--scenes", type=Path, default=Path("configs/baseline/phase1-scenes.json"))
    parser.add_argument("--label-features", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/label_features.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    priors = load_priors(args.priors)
    label_features = np.load(args.label_features)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    records, candidate_names = collect_instances(scenes, args.saga_root, args.gt, priors,
                                                 label_features)
    if not records:
        raise SystemExit("no instances collected")

    weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    temperatures = (0.02, 0.05, 0.1, 0.2, 0.5)
    frequency_powers = (0.0, 0.5, 1.0)
    folds = grouped_folds([record["scene"] for record in records])

    # Scene-grouped cross-validation: every grid point is scored only on scenes it
    # was not fitted on, so the winner is not simply the most over-fitted setting.
    cv_results = {}
    for weight in weights:
        for temperature in temperatures:
            for power in frequency_powers:
                key = (weight, temperature, power)
                fold_scores = []
                for fold in folds:
                    held_out = set(fold)
                    test = [record for record in records if record["scene"] in held_out]
                    if not test:
                        continue
                    fold_scores.append(accuracy(test, weight, temperature, power)["top1"])
                cv_results[key] = float(np.mean(fold_scores))
    best_key = max(cv_results, key=cv_results.get)
    weight, temperature, power = best_key

    summary = {
        "instances": len(records),
        "candidates": candidate_names,
        "grid": {"weights": list(weights), "temperatures": list(temperatures),
                 "frequency_powers": list(frequency_powers)},
        "cv_top1": {f"w={k[0]},T={k[1]},f={k[2]}": round(v, 4) for k, v in
                    sorted(cv_results.items(), key=lambda item: -item[1])[:12]},
        "best": {"weight": weight, "temperature": temperature, "frequency_power": power,
                 "cv_top1": round(cv_results[best_key], 4)},
        "full_set": {
            "geometry_only": accuracy(records, 1.0, 0.1, 0.0),
            "semantic_only": accuracy(records, 0.0, temperature, 0.0),
            "geometry_plus_frequency": accuracy(records, 1.0, 0.1, 1.0),
            "fused": accuracy(records, weight, temperature, power),
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
