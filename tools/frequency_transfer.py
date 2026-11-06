"""Is the class frequency prior the reason a correctly recovered object is misnamed?

The 271-point blob in scene0607_00 is spatially right (cup, IoU 0.35, purity 0.68,
size 0.28x0.22x0.19 m) but every available channel names it something else. Its size
is close to the prior's own cup size (0.24 m diagonal), so the suspicion is that the
class-frequency term -- 347 trash-can training instances against 52 cups -- outvotes
the geometry.

This tool answers two questions:

1. for that blob specifically, where does ``cup`` rank under geometry alone, under
   geometry plus the global ScanNet frequency, and under geometry plus a frequency
   estimated from the scene's own predictions?
2. over the 467 evaluable GT instances, how does class accuracy change when the
   frequency source is swapped (global / scene / none)?

    python tools/frequency_transfer.py --output outputs/frequency-transfer.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def ranked(scores: np.ndarray, names: list[str]) -> list[tuple[str, float]]:
    order = np.argsort(-scores)
    return [(names[int(index)], float(scores[int(index)])) for index in order]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--predictions", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/full/a0"))
    parser.add_argument("--scenes", type=Path, default=Path("configs/baseline/phase1-scenes.json"))
    parser.add_argument("--priors", type=Path, default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--probe-scene", default="scene0607_00")
    parser.add_argument("--probe-blob", type=int, default=64,
                        help="instance id in the recovered arm; pass -1 to skip the probe")
    parser.add_argument("--recovered", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/rec_geo/m1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.class_posterior import ALIAS, gaussian_logpdf, load_fusion_priors
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy

    priors = load_fusion_priors(args.priors)
    names = priors.candidates
    global_frequency = priors.frequency
    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]

    def geometry_scores(dims: np.ndarray) -> np.ndarray:
        log_dims = np.log(np.maximum(np.sort(dims)[::-1], 1e-4))
        return gaussian_logpdf(log_dims, priors.mean, priors.covariance)[priors.prior_columns]

    # ---- probe blob -------------------------------------------------------
    probe = None
    if args.probe_blob >= 0:
        scene = args.probe_scene
        payload = json.loads((args.recovered / scene / "output.json").read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"])
        own = np.flatnonzero(labels == args.probe_blob)
        if len(own):
            xyz = load_ply_xyz(args.saga_root / scene /
                               "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
            points = xyz[own]
            centred = points - points.mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            projected = centred @ vt.T
            dims = np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]
            geometry = geometry_scores(dims)
            probe = {
                "scene": scene, "instance": args.probe_blob, "points": int(len(own)),
                "dims_m": [round(float(value), 3) for value in dims],
                "geometry_only": ranked(geometry, names)[:8],
                "geometry_plus_global": ranked(geometry + 0.5 * global_frequency, names)[:8],
                "cup_rank_geometry": int([name for name, _ in ranked(geometry, names)].index("cup")) + 1
                if "cup" in names else None,
                "cup_rank_with_frequency": int([name for name, _ in ranked(
                    geometry + 0.5 * global_frequency, names)].index("cup")) + 1
                if "cup" in names else None,
            }

    # ---- class accuracy over evaluable GT instances -----------------------
    class_index = {name: position for position, name in enumerate(names)}
    rows = []
    for scene in scenes:
        root = args.saga_root / scene
        gt_path = args.gt / f"{scene}.npz"
        output = args.predictions / scene / "output.json"
        ply = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and output.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        category = np.full(len(xyz), -1, dtype=np.int64)
        category[mapped] = ground.semantic[nearest[mapped]]
        support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)

        payload = json.loads(output.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"])
        # scene frequency: how often each class appears among this scene's predictions
        counts = np.zeros(len(names), dtype=np.float64)
        for key in payload["instances"]:
            predicted_class = str(payload["instances"][key].get("class", "")).lower()
            position = class_index.get(predicted_class)
            if position is not None:
                counts[position] += 1.0
        scene_frequency = np.log((counts + 0.5) / (counts + 0.5).sum())

        for instance_id in [int(key) for key in payload["instances"]]:
            own = np.flatnonzero(labels == instance_id)
            if len(own) < 30:
                continue
            values, occurrences = np.unique(truth[own], return_counts=True)
            best, best_gt = 0.0, -1
            for value, count in zip(values, occurrences):
                if value <= 0:
                    continue
                iou = count / (len(own) + int(support[value]) - count)
                if iou > best:
                    best, best_gt = iou, int(value)
            if best < 0.25 or best_gt < 0:
                continue
            gt_labels = np.unique(category[truth == best_gt])
            gt_labels = gt_labels[gt_labels >= 0]
            if not len(gt_labels):
                continue
            gt_class = ALIAS.get(canonical[int(gt_labels[0])], canonical[int(gt_labels[0])])
            points = xyz[own]
            centred = points - points.mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            projected = centred @ vt.T
            dims = np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]
            geometry = geometry_scores(dims)
            rows.append({"geometry": geometry, "gt": gt_class, "scene": scene,
                         "support": int(len(own))})
        print(f"{scene}: {len(rows)}", flush=True)

    summary = {"matched_instances": len(rows), "probe": probe, "settings": {}}
    for weight in (0.25, 0.5, 1.0):
        hits = sum(1 for row in rows
                   if names[int(np.argmax(row["geometry"] + weight * global_frequency))] == row["gt"])
        summary["settings"][f"global_{weight}"] = round(hits / max(len(rows), 1), 4)
    # scene frequency needs a per-scene prior, so group the instances first
    by_scene: dict[str, list] = {}
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row)
    for weight in (0.25, 0.5, 1.0):
        hits = total = 0
        for scene, scene_rows in by_scene.items():
            output = args.predictions / scene / "output.json"
            payload = json.loads(output.read_text(encoding="utf-8"))
            counts = np.zeros(len(names), dtype=np.float64)
            for key in payload["instances"]:
                position = class_index.get(str(payload["instances"][key].get("class", "")).lower())
                if position is not None:
                    counts[position] += 1.0
            scene_frequency = np.log((counts + 0.5) / (counts + 0.5).sum())
            for row in scene_rows:
                total += 1
                if names[int(np.argmax(row["geometry"] + weight * scene_frequency))] == row["gt"]:
                    hits += 1
        summary["settings"][f"scene_{weight}"] = round(hits / max(total, 1), 4)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
