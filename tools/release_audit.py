"""Audit how much of each ground-truth instance the reject option would release.

Before building the new membership into the clustering, measure what it would do:
the tail objects should be released from their hosts, while the hosts themselves
must stay intact. The audit fits the per-instance models on the baseline A0
prediction, computes the release mask for three evidence settings, and reports the
released fraction per GT instance and per support bucket.

    python tools/release_audit.py --predictions outputs/full/a0 --gt outputs/gt \
        --saga-root ... --scenes configs/baseline/phase1-scenes.json \
        --output outputs/release-audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from category_priors.membership import fit_instance_models, release_mask  # noqa: E402

BUCKETS = {"<1500": (0, 1500), "1500-5000": (1500, 5000), ">=5000": (5000, 10 ** 12)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-members", type=int, default=200)
    parser.add_argument("--max-release-fraction", type=float, default=0.20)
    parser.add_argument("--feature-factor", type=float, default=1.0)
    parser.add_argument("--modes", nargs="+", default=["feature", "surface", "both"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows: list[dict] = []
    skipped: list[str] = []
    for scene in scenes:
        prediction = args.predictions / scene / "output.json"
        gt_path = args.gt / f"{scene}.npz"
        root = args.saga_root / scene
        ply_xyz = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        ply_feature = root / "saga/contrastive_feature_point_cloud.ply"
        if not (prediction.is_file() and gt_path.is_file() and ply_xyz.is_file() and ply_feature.is_file()):
            skipped.append(scene)
            continue
        xyz = load_ply_xyz(ply_xyz)
        features = read_ply_features(ply_feature, FEATURE_PREFIX)
        norm = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norm, 1e-8)
        labels = np.asarray(json.loads(prediction.read_text(encoding="utf-8"))["point_labels"])

        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius,
                                                   workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)

        models = fit_instance_models(xyz, features, labels, min_members=args.min_members,
                                     surface_tolerance=0.03)
        results = {mode: release_mask(xyz, features, labels, models, mode=mode,
                                      feature_factor=args.feature_factor,
                                      max_release_fraction=args.max_release_fraction)
                   for mode in args.modes}

        assigned = {}
        for instance in sorted(int(v) for v in np.unique(truth) if v > 0):
            own = truth == instance
            values = labels[own]
            values = values[values >= 0]
            host = int(np.bincount(values).argmax()) if len(values) else -1
            assigned[instance] = host
        # A predicted instance is a *host of others* only when it also holds a
        # substantial share of some other GT instance.  The first version treated
        # every instance that appeared as anybody's host, which marked all rows.
        shared_hosts = set()
        for instance, host in assigned.items():
            if host < 0:
                continue
            for other in assigned:
                if other == instance:
                    continue
                overlap = int(np.sum((truth == other) & (labels == host)))
                if overlap >= 0.2 * max(int(support[other]), 1):
                    shared_hosts.add(host)

        for instance in sorted(int(v) for v in np.unique(truth) if v > 0):
            own = truth == instance
            row = {"scene": scene, "instance": instance, "support": int(support[instance]),
                   "host": assigned[instance], "is_host_of_others": assigned[instance] in shared_hosts}
            for mode, mask in results.items():
                row[f"released_{mode}"] = round(float(mask[own].mean()), 4)
            rows.append(row)
        print(scene, len(rows), flush=True)

    summary = {"scenes": len(rows) and len({row["scene"] for row in rows}),
               "skipped": skipped, "modes": args.modes, "buckets": {}}
    for mode in args.modes:
        key = f"released_{mode}"
        block = {}
        for bucket, (low, high) in BUCKETS.items():
            subset = [row for row in rows if low <= row["support"] < high]
            if not subset:
                continue
            values = np.array([row[key] for row in subset])
            block[bucket] = {"instances": len(subset),
                             "median": round(float(np.median(values)), 4),
                             "mean": round(float(values.mean()), 4),
                             "ge_50pct": round(float((values >= 0.5).mean()), 4)}
        tail = block.get("<1500", {}).get("median", 0.0)
        head = block.get(">=5000", {}).get("median", 1.0)
        block["separation"] = round(tail / head, 3) if head > 1e-6 else None
        summary["buckets"][mode] = block
    print(json.dumps(summary["buckets"], ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "rows": rows},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
