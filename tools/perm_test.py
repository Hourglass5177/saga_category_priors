"""Is the real class-to-size pairing better than random pairings?

The earlier control shuffled the pairing once and got 18 strict hits against 17 for the true
pairing, which proves nothing: one draw from a distribution says nothing about where the true
pairing sits in it. This script keeps the candidate blobs, the CLIP scores and the threshold
fixed, draws many random pairings, and reports the strict-hit count of the true pairing against
that distribution.

    python tools/perm_test.py --predictions ../outputs/all70 --scenes ../scratch/hold70.json \
        --clip-scores ../outputs/blob_scores_all.json --draws 100 --output ../outputs/perm.json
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

from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from category_priors.taxonomy import load_taxonomy  # noqa: E402
from tools.noise_rescue import rescue_scene, prior_scales  # noqa: E402
from tools.target_eval import _vertex_instance_classes  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def strict_hits(payload, truth, gt_classes, target_classes) -> int:
    """Instances that cover a target GT with IoU >= 0.25 and carry its class name."""
    labels = np.asarray(payload["point_labels"], dtype=np.int64)
    hits = 0
    for instance in target_classes:
        own = truth == instance
        if not own.any():
            continue
        best_iou, best_id = 0.0, -1
        for value in np.unique(labels[own]).tolist():
            if value < 0:
                continue
            block = labels == value
            shared = int(np.count_nonzero(block & own))
            union = int(np.count_nonzero(block)) + int(own.sum()) - shared
            iou = shared / max(union, 1)
            if iou > best_iou:
                best_iou, best_id = iou, int(value)
        if best_iou < 0.25 or best_id < 0:
            continue
        name = str(payload["instances"].get(str(best_id), {}).get("class", "")).lower()
        hits += int(name == str(gt_classes.get(instance, "")).lower())
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--clip-scores", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--min-points", type=int, default=40)
    parser.add_argument("--max-aspect", type=float, default=2.0)
    parser.add_argument("--max-ratio", type=float, default=1.3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scores = json.loads(args.clip_scores.read_text(encoding="utf-8"))
    scales = prior_scales(args.priors)
    classes = load_taxonomy().canonical_classes
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]

    prepared = []
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        payload = json.loads(source.read_text(encoding="utf-8"))
        xyz = load_ply_xyz(args.xyz_root / scene /
                           "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        from scipy.spatial import cKDTree
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, classes)
        target = [value for value, name in gt_classes.items() if name in set(classes)]
        prepared.append((scene, payload, xyz, truth, gt_classes, target))
    print(f"准备场景 {len(prepared)}", flush=True)

    def run(mode: str, seed: int) -> int:
        total = 0
        for scene, payload, xyz, truth, gt_classes, target in prepared:
            result, _ = rescue_scene(payload, xyz, scales, mode="class",
                                     scores=scores.get(scene, {}), max_ratio=args.max_ratio,
                                     max_aspect=args.max_aspect, min_points=args.min_points,
                                     threshold=args.threshold, seed=seed)
            total += strict_hits(result, truth, gt_classes, target)
        return total

    true_hits = run("class", 0)
    draws = [run("shuffle", seed) for seed in range(1, args.draws + 1)]
    better = sum(1 for value in draws if value >= true_hits)
    payload = {"true_hits": true_hits, "draws": draws,
               "mean": float(np.mean(draws)), "max": int(np.max(draws)),
               "p_perm": round((1 + better) / (1 + len(draws)), 4)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("true_hits", "mean", "max", "p_perm")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
