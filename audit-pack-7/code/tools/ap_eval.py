"""Average precision at fixed IoU, with a confidence that never looks at the ground truth.

The strict-hit table counts everything at one IoU and one confidence, which hides how the
predictions rank. AP needs a confidence per instance; here it is the CLIP top-1 cosine times
the square root of the support, both of which come from the prediction alone. Both AP25 and
AP50 match the ScanNet convention of one-to-one greedy matching at that IoU.

    python tools/ap_eval.py --predictions ../outputs/armC_t020 --scenes ../scratch/scenes_small.json \
        --naming ../outputs/naming_probe.json --output ../outputs/ap_c.json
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


def average_precision(matches: list[tuple[float, int]], total: int) -> float:
    """Area under the precision-recall curve for ranked predictions with binary matches."""
    if not matches or total <= 0:
        return 0.0
    ranked = sorted(matches, key=lambda item: -item[0])
    hits, precision, previous_recall, area = 0, [], 0.0, 0.0
    for position, (_, match) in enumerate(ranked, start=1):
        hits += match
        recall = hits / total
        if match:
            area += (recall - previous_recall) * (hits / position)
            previous_recall = recall
    return float(area)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--naming", type=Path, default=None,
                        help="clip_name output; its top-1 cosine becomes the confidence")
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--confidence", default="combined",
                        choices=("cos", "margin", "support", "stability", "combined"),
                        help="ranking score for the PR curve; none of them reads the GT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from tools.target_eval import _vertex_instance_classes

    # every confidence below comes from the prediction alone; none of them looks at the GT
    naming_rows = {}
    if args.naming is not None and args.naming.is_file():
        for row in json.loads(args.naming.read_text(encoding="utf-8"))["rows"]:
            naming_rows[(row["scene"], int(row["instance"]))] = row

    def score_of(key, support: float) -> float:
        row = naming_rows.get(key)
        top = (row or {}).get("top3") or []
        cosine = float(top[0][1]) if top else 0.0
        margin = cosine - float(top[1][1]) if len(top) > 1 else cosine
        votes = (row or {}).get("view_votes") or []
        stability = (sum(1 for vote in votes if vote.get("top1") == top[0][0]) / len(votes)
                     if votes and top else 0.5)
        if args.confidence == "cos":
            return cosine
        if args.confidence == "margin":
            return margin
        if args.confidence == "support":
            return support
        if args.confidence == "stability":
            return stability
        return cosine * np.sqrt(max(support, 1.0))

    classes = load_taxonomy().canonical_classes
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    result = {}
    for threshold in (0.25, 0.50):
        matches, total_gt = [], 0
        for scene in scenes:
            source = args.predictions / scene / "output.json"
            gt_path = args.gt / f"{scene}.npz"
            if not source.is_file() or not gt_path.is_file():
                continue
            payload = json.loads(source.read_text(encoding="utf-8"))
            labels = np.asarray(payload["point_labels"], dtype=np.int64)
            xyz = load_ply_xyz(args.xyz_root / scene /
                               "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
            coords, ground = load_ground_truth_npz(gt_path, scene)
            distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                      workers=-1)
            mapped = np.isfinite(distance)
            truth = np.full(len(xyz), -1, dtype=np.int64)
            truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
            gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, classes)
            target = [value for value, name in gt_classes.items() if name in set(classes)]
            total_gt += len(target)
            for value in sorted(set(labels[labels >= 0].tolist())):
                members = labels == value
                best_iou, best_gt = 0.0, None
                for instance in np.unique(truth[members]).tolist():
                    if instance <= 0:
                        continue
                    own = truth == instance
                    shared = int(np.count_nonzero(own & members))
                    union = int(np.count_nonzero(own | members))
                    iou = shared / max(union, 1)
                    if iou > best_iou:
                        best_iou, best_gt = iou, instance
                if best_gt is None or best_iou < threshold:
                    continue
                predicted = str(payload["instances"].get(str(value), {}).get("class", "")).lower()
                wanted = str(gt_classes.get(best_gt, "")).lower()
                match = int(predicted == wanted)
                support = float(np.count_nonzero(members))
                matches.append((score_of((scene, value), support), match))
        result[f"AP{int(threshold * 100)}"] = round(average_precision(matches, total_gt), 4)
        result[f"AP{int(threshold * 100)}_gt"] = total_gt
        result[f"AP{int(threshold * 100)}_preds"] = len(matches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
