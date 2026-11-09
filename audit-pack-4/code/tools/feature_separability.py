"""How well does a feature field separate a target from the surface it sits on?

Appearance features separate an object from the background easily (AUC 0.83 measured
earlier) but not from the table, shelf or wall it touches (about 0.5, i.e. chance). That
number is the whole reason the clustering and assignment experiments failed, so it is worth
measuring directly instead of inferring it again from end-to-end recall.

For every frozen target:

* **cohesion**    -- mean cosine similarity inside the target's own Gaussians;
* **separation**  -- mean cosine similarity between the target and the Gaussians within
                     ``--ring`` metres of it that do not belong to it (the support surface).

A feature field that knows instances has cohesion high and separation low. The same scene can
be measured for several feature files, which is how a retrained field is compared.

    python tools/feature_separability.py --scenes ../scenes6t.json --gt ../outputs/gt \
        --saga-root <scannet-saga> --features <scene>/saga/contrastive_feature_point_cloud.ply \
        --output ../outputs/separability_baseline.json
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

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def sample_rows(array: np.ndarray, count: int, rng) -> np.ndarray:
    if len(array) <= count:
        return array
    return array[rng.choice(len(array), count, replace=False)]


def mean_cosine(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0 or len(right) == 0:
        return float("nan")
    similarity = left @ right.T
    return float(similarity.mean())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--targets", type=Path,
                        default=ROOT / "configs/tail/targets-audited.json")
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply",
                        help="feature PLY path relative to the scene root")
    parser.add_argument("--ring", type=float, default=0.10,
                        help="metres around the target that count as its support surface")
    parser.add_argument("--max-points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features

    frozen = json.loads(args.targets.read_text(encoding="utf-8"))
    targets = [entry for entry in frozen["targets"] if entry["status"] == "keep"]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    wanted = {scene: [entry for entry in targets if entry["scene"] == scene] for scene in scenes}
    rng = np.random.default_rng(args.seed)

    rows = []
    for scene, entries in wanted.items():
        if not entries:
            continue
        root = args.saga_root / scene
        xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        features = read_ply_features(root / args.features, FEATURE_PREFIX)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, 1e-8)
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        tree = cKDTree(coords)
        distance, nearest = tree.query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        xyz_tree = cKDTree(xyz)

        for entry in entries:
            own = np.flatnonzero(truth == int(entry["instance"]))
            if len(own) < 20:
                continue
            neighbours = xyz_tree.query_ball_point(xyz[own], r=args.ring)
            candidates = np.unique(np.concatenate([np.asarray(item, dtype=np.int64)
                                                   for item in neighbours]))
            ring = candidates[truth[candidates] != int(entry["instance"])]
            if len(ring) < 20:
                continue
            mine = sample_rows(own, args.max_points, rng)
            theirs = sample_rows(ring, args.max_points, rng)
            rows.append({
                "scene": scene, "instance": int(entry["instance"]), "class": entry["class"],
                "support": int(len(own)), "ring": int(len(ring)),
                "cohesion": round(mean_cosine(features[mine], features[mine]), 4),
                "separation": round(mean_cosine(features[mine], features[theirs]), 4),
            })

    cohesion = [row["cohesion"] for row in rows]
    separation = [row["separation"] for row in rows]
    summary = {
        "features": args.features,
        "targets": len(rows),
        "cohesion_median": round(float(np.median(cohesion)), 4) if rows else None,
        "separation_median": round(float(np.median(separation)), 4) if rows else None,
        "margin_median": round(float(np.median(np.array(cohesion) - np.array(separation))), 4)
        if rows else None,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in
                      ("targets", "cohesion_median", "separation_median", "margin_median")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
