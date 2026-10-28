"""Follow every labelled instance through the post-process levels.

Reads the stage traces written by ``postprocess.py --stage_trace_path`` and the
ground truth, then reports where each GT instance loses its own label:

    L1 global_full_assignment   global HDBSCAN assignment of all Gaussians
    L2 other_class_candidates   semantic-guided small-object branch
    L3 merged_partition         after merging branch instances
    L4 post_global_knn          after the 256-neighbour majority vote
    L5 post_filter              after dropping instances with < 10 Gaussians
    L6 exported_prediction      after the class table and reindexing

    python tools/long_tail_trace.py --outputs /root/autodl-tmp/outputs/b0-20261029 \
        --gt /root/autodl-tmp/outputs/b0-20261029/gt \
        --saga-root /root/autodl-tmp/saga/data/scannet-saga \
        --scenes configs/baseline/phase1-scenes.json --report /root/.../trace.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from long_tail_stats import read_ply_xyz  # noqa: E402

LEVELS = ("global_full_assignment", "other_class_candidates", "merged_partition",
          "post_global_knn", "post_filter", "exported_prediction")
# ``other_class_candidates`` is a branch-only map (mostly -1), not a successor of
# the global assignment, so it is reported but never used as a death level.
CHAIN = ("global_full_assignment", "merged_partition", "post_global_knn",
         "post_filter", "exported_prediction")
RADIUS = 0.05
MIN_IOU = 0.25


def gaussian_instances(gt_coords: np.ndarray, gt_instance: np.ndarray,
                       gaussian_xyz: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    tree = cKDTree(gt_coords)
    distances, nearest = tree.query(gaussian_xyz, k=1, distance_upper_bound=RADIUS, workers=-1)
    mapped = np.isfinite(distances)
    result = np.zeros(len(gaussian_xyz), dtype=np.int64)
    result[mapped] = gt_instance[nearest[mapped]]
    return result


def label_sizes(labels: np.ndarray) -> np.ndarray:
    """Gaussian count per predicted label, computed once per level."""
    positive = labels[labels >= 0]
    return np.bincount(positive, minlength=int(positive.max()) + 1 if positive.size else 1)


def best_iou(own: np.ndarray, labels: np.ndarray, total: np.ndarray) -> tuple[float, int]:
    """Best overlap between the GT instance's Gaussians and any predicted label."""
    values, counts = np.unique(labels[own], return_counts=True)
    keep = values >= 0
    if not keep.any():
        return 0.0, -1
    values, counts = values[keep], counts[keep]
    ious = counts / (own.sum() + total[values] - counts)
    index = int(np.argmax(ious))
    return float(ious[index]), int(values[index])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows, skipped = [], []
    for index, scene in enumerate(scenes, 1):
        trace_path = args.outputs / scene / "stage_trace.npz"
        gt_path = args.gt / f"{scene}.npz"
        if not (trace_path.is_file() and gt_path.is_file()):
            skipped.append(scene)
            continue
        payload = np.load(gt_path)
        coords, semantic, instance = payload["coords"], payload["semantic"], payload["instance"]
        gaussian_xyz = read_ply_xyz(
            args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        with np.load(trace_path) as trace:
            levels = {name: trace[name] for name in LEVELS if name in trace.files}
        if len(next(iter(levels.values()))) != len(gaussian_xyz):
            raise ValueError(f"{scene}: trace and point cloud disagree")
        gaussian_instance = gaussian_instances(coords, instance, gaussian_xyz)
        totals = {name: label_sizes(levels[name]) for name in LEVELS if name in levels}

        for value in sorted(set(np.unique(instance)) - {0}):
            own = gaussian_instance == value
            vertices = instance == value
            class_ids = np.unique(semantic[vertices])
            class_ids = class_ids[class_ids >= 0]
            ious, labels = [], []
            for name in LEVELS:
                if name not in levels:
                    ious.append(0.0)
                    labels.append(-1)
                    continue
                iou, label = best_iou(own, levels[name], totals[name])
                ious.append(iou)
                labels.append(label)
            death = "alive"
            for name in CHAIN:
                if ious[LEVELS.index(name)] < MIN_IOU:
                    death = name
                    break
            if death == "alive" and ious[LEVELS.index("exported_prediction")] < 0.5:
                death = "alive_low_iou"
            rows.append(dict(scene=scene, instance=int(value),
                             category=int(class_ids[0]) if len(class_ids) else -1,
                             labelled_vertices=int(vertices.sum()),
                             gaussians=int(own.sum()),
                             **{f"iou_{name}": round(iou, 4) for name, iou in zip(LEVELS, ious)},
                             **{f"label_{name}": label for name, label in zip(LEVELS, labels)},
                             death=death))
        print(f"[{index}/{len(scenes)}] {scene}: {sum(1 for r in rows if r['scene'] == scene)} instances",
              flush=True)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with (args.report.parent / "trace-instances.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "scenes": len(scenes), "scenes_skipped": skipped, "instances": len(rows),
        "death_counts": dict(Counter(row["death"] for row in rows).most_common()),
        "by_branch": dict(Counter(
            "semantic_branch" if row["label_other_class_candidates"] >= 0 else "global_only"
            for row in rows).most_common()),
    }
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
