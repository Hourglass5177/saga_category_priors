"""Does a local background reference make an AMG seed read out its object better?

The pipeline has class-agnostic features and a pile of automatic 2D mask lifts. What it
lacks is a rule that turns a seed into "the object, not the surface it sits on". Two
readouts are compared on exactly the same candidates, features and regions:

    absolute:  s+(i) = cos(f_i, mu_S)
    relative:  sΔ(i) = cos(f_i, mu_S) - cos(f_i, mu_B)

``mu_S`` is the seed's own mean feature and ``mu_B`` the mean of the visible region
around it that the seed does not cover. The relative score is invariant to any shared
rotation of the feature space, which the absolute score is not -- the earlier
leave-one-scene-out attempt failed using an absolute direction, and per-scene features
are trained independently, so their channel directions are not commensurate.

Candidate formation and candidate selection are reported separately, because they fail
for different reasons: a pool that already contains the object needs a selector, a pool
that does not needs a different readout.

    python tools/relative_readout.py --scenes-config scales26.json --output outputs/readout.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def normalise(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes-config", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--candidates", type=Path, required=True,
                        help="directory of <scene>.json AMG lifts")
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--max-support", type=int, default=4000)
    parser.add_argument("--roi-radius", type=float, default=0.6)
    parser.add_argument("--max-roi", type=int, default=8000)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features

    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]
    scenes = json.loads(args.scenes_config.read_text(encoding="utf-8"))["scenes"]

    targets: list[dict] = []
    pool: dict[str, int] = {}
    for scene in scenes:
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        feature_ply = args.saga_root / scene / "saga/contrastive_feature_point_cloud.ply"
        candidate_path = args.candidates / f"{scene}.json"
        if not all(path.is_file() for path in (gt_path, ply, feature_ply, candidate_path)):
            continue
        xyz = load_ply_xyz(ply)
        features = normalise(read_ply_features(feature_ply, FEATURE_PREFIX))
        candidates = json.loads(candidate_path.read_text(encoding="utf-8"))["candidates"]
        # ground truth is read only to score the finished masks, never to build them
        coords, ground = load_ground_truth_npz(gt_path, scene)
        truth = np.zeros(len(xyz), dtype=np.int64)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth[mapped] = ground.instance[nearest[mapped]]
        support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)
        small = []
        for instance_id in np.unique(ground.instance):
            if instance_id <= 0:
                continue
            labelled = (ground.instance == instance_id) & (ground.semantic >= 0)
            if not labelled.any():
                continue
            name = canonical[int(np.bincount(ground.semantic[labelled]).argmax())]
            size = int(support[instance_id]) if instance_id < len(support) else 0
            if size < 1500:
                small.append({"instance": int(instance_id), "class": name, "support": size})
        targets.extend({"scene": scene, **item} for item in small)

        best = {item["instance"]: {"absolute": 0.0, "relative": 0.0, "seed": 0.0} for item in small}
        accepted = 0
        for candidate in candidates:
            members = np.asarray(candidate.get("members", []), dtype=np.int64)
            if not (args.min_support <= len(members) <= args.max_support):
                continue
            accepted += 1
            centroid = xyz[members].mean(axis=0)
            region = np.flatnonzero(np.linalg.norm(xyz - centroid, axis=1) <= args.roi_radius)
            if len(region) > args.max_roi:
                order = np.argsort(np.linalg.norm(xyz[region] - centroid, axis=1))[: args.max_roi]
                region = region[order]
            inside = np.zeros(len(xyz), dtype=bool)
            inside[members] = True
            seed_mask = inside[region]
            if seed_mask.sum() < 5 or (~seed_mask).sum() < 5:
                continue
            mu_seed = norm_me(features[region][seed_mask])
            mu_background = norm_me(features[region][~seed_mask])
            cosine_seed = features[region] @ mu_seed
            cosine_background = features[region] @ mu_background
            keep = max(int(seed_mask.sum()), 5)
            for arm, score in (("absolute", cosine_seed), ("relative", cosine_seed - cosine_background)):
                chosen = region[np.argsort(-score)[:keep]]
                hit = truth[chosen]
                for instance_id, record in best.items():
                    overlap = int(np.count_nonzero(hit == instance_id))
                    if not overlap:
                        continue
                    size = int(support[instance_id]) if instance_id < len(support) else 0
                    iou = overlap / float(len(chosen) + size - overlap)
                    record[arm] = max(record[arm], iou)
            # the raw seed is the control: does the readout beat handing back the seed?
            for instance_id, record in best.items():
                overlap = int(np.count_nonzero(truth[members] == instance_id))
                if overlap:
                    size = int(support[instance_id]) if instance_id < len(support) else 0
                    record["seed"] = max(record["seed"], overlap / float(len(members) + size - overlap))
        for item in targets:
            if item["scene"] != scene:
                continue
            record = best[item["instance"]]
            for arm in ("absolute", "relative", "seed"):
                item[f"iou_{arm}"] = round(float(record[arm]), 4)
        pool[scene] = accepted
        print(f"{scene}: {accepted} candidates, {len(small)} small targets", flush=True)

    summary = {}
    for arm in ("seed", "absolute", "relative"):
        key = f"iou_{arm}"
        values = np.array([item[key] for item in targets if key in item])
        if not len(values):
            continue
        summary[arm] = {
            "targets": int(len(values)),
            "recall_at_iou": round(float((values >= args.iou).mean()), 4),
            "recall_at_half": round(float((values >= 0.5).mean()), 4),
            "median_iou": round(float(np.median(values)), 4),
        }
    report = {"targets": targets, "pool_per_scene": pool, "summary": summary,
              "scenes": len(pool)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def norm_me(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=0)
    return mean / max(float(np.linalg.norm(mean)), 1e-8)


if __name__ == "__main__":
    raise SystemExit(main())
