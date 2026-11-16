"""Per-GT-instance hit/strict status for a prediction directory.

target_eval reports aggregates; P2c needs to know which host-absorbed targets are
actually strict misses (not just host-majority).  This tool writes one row per GT
instance of the requested classes with best prediction, IoU, hit and strict.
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
DEFAULT_GT = Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt")
TARGET8 = ("cup", "book", "socket", "switch", "speaker", "lamp", "phone", "trash can")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--classes", nargs="+", default=list(TARGET8))
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy, normalize_label
    from tools.target_eval import _names_equal, _vertex_instance_classes

    canonical = [str(name) for name in load_taxonomy().canonical_classes]
    wanted = {normalize_label(name) for name in args.classes}
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = []
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/" \
                                     "scene_point_cloud.ply"
        if not (source.is_file() and gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        payload = json.loads(source.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"], dtype=np.int64).reshape(-1)
        pred_classes = {int(key): normalize_label(value.get("class", ""))
                        for key, value in payload.get("instances", {}).items()}
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, canonical)
        for gt_id, gt_class in gt_classes.items():
            if gt_class is None or gt_class not in wanted:
                continue
            own = truth == gt_id
            if not own.any():
                continue
            best_iou, best_id = 0.0, -1
            strict_iou, strict_id = 0.0, -1
            hit = False
            for value in np.unique(labels[own]).tolist():
                if value < 0:
                    continue
                block = labels == value
                shared = int(np.count_nonzero(block & own))
                union = int(np.count_nonzero(block)) + int(own.sum()) - shared
                iou = shared / max(union, 1)
                if iou > best_iou:
                    best_iou, best_id = iou, int(value)
                if iou >= args.iou:
                    hit = True
                    if _names_equal(gt_class, pred_classes.get(int(value), "")) and iou > strict_iou:
                        strict_iou, strict_id = iou, int(value)
            best_class = pred_classes.get(best_id, "")
            strict = bool(hit and strict_id >= 0)
            rows.append({
                "scene": scene, "gt": int(gt_id), "class": gt_class,
                "support": int(own.sum()), "best_pred": best_id,
                "best_iou": round(float(best_iou), 4), "pred_class": best_class,
                "hit": bool(hit), "strict": strict,
                "strict_pred": strict_id, "strict_iou": round(float(strict_iou), 4),
            })
    payload = {"rows": rows, "n": len(rows),
               "hit": sum(1 for row in rows if row["hit"]),
               "strict": sum(1 for row in rows if row["strict"])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("n", "hit", "strict")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
