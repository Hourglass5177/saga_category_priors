"""Average precision with the matching rules instance benchmarks actually use.

The earlier version had two defects that made its numbers unusable: predictions below the IoU
threshold were dropped instead of counted as false positives, and several predictions covering
one ground-truth object could each count as a true positive. It also pooled every class into a
single PR curve.

This version follows the ScanNet protocol: one-to-one greedy matching in descending confidence
order, every unmatched or duplicate prediction counted as a false positive, AP computed per
class and macro-averaged over the classes that have ground truth. ``void`` regions are not
modelled, so numbers stay comparable across arms rather than to the official leaderboard.

    python tools/ap_eval.py --predictions ../outputs/armC --scenes ../scratch/hold.json \
        --naming ../outputs/naming_probe.json --confidence margin --output ../outputs/ap.json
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


def average_precision(ranked: list[tuple[float, int]], total: int) -> float:
    """Area under the precision-recall curve of one class's ranked predictions."""
    if total <= 0 or not ranked:
        return 0.0
    hits, previous_recall, area = 0, 0.0, 0.0
    for position, (_, true_positive) in enumerate(sorted(ranked, key=lambda item: -item[0]),
                                                  start=1):
        if not true_positive:
            continue
        hits += 1
        recall = hits / total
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
                        help="clip_name output used for the confidence")
    parser.add_argument("--confidence", default="margin",
                        choices=("cos", "margin", "support", "stability", "combined"))
    parser.add_argument("--missing-confidence", default="zero", choices=("zero", "support"),
                        help="confidence for predictions absent from --naming and --blob-scores; "
                             "'support' keeps them ranked by instance size, but that is a "
                             "different scale from the cosine margin and was the 2026-11-16 bug")
    parser.add_argument("--blob-scores", type=Path, default=None,
                        help="clip_name --scores-out file; rescued instances use their blob "
                             "cosine margin, the same scale as named instances")
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.class_posterior import ALIAS as PRIOR_ALIAS
    from category_priors.taxonomy import load_taxonomy, normalize_label
    from tools.target_eval import _vertex_instance_classes

    alias_to_canonical = {prior: canonical for canonical, prior in PRIOR_ALIAS.items()}

    def canonical(name) -> str:
        key = normalize_label(str(name or ""))
        return alias_to_canonical.get(key, key)

    naming_rows = {}
    if args.naming is not None and args.naming.is_file():
        for row in json.loads(args.naming.read_text(encoding="utf-8"))["rows"]:
            naming_rows[(row["scene"], int(row["instance"]))] = row
    blob_scores = {}
    if args.blob_scores is not None and args.blob_scores.is_file():
        blob_scores = json.loads(args.blob_scores.read_text(encoding="utf-8"))

    def confidence_of(key, support: float, scene: str, blob) -> float:
        row = naming_rows.get(key)
        top = (row or {}).get("top3") or []
        if row is not None:
            cosine = float(top[0][1]) if top else 0.0
            margin = cosine - float(top[1][1]) if len(top) > 1 else cosine
            votes = (row or {}).get("view_votes") or []
            stability = (sum(1 for vote in votes if vote.get("top1") == top[0][0]) / len(votes)
                         if votes and top else 0.5)
            return {"cos": cosine, "margin": margin, "support": support,
                    "stability": stability,
                    "combined": cosine * np.sqrt(max(support, 1.0))}[args.confidence]
        if blob is not None:
            entry = (blob_scores.get(scene) or {}).get(str(blob))
            values = (entry or {}).get("scores") or []
            if values:
                ordered = sorted((float(value) for value in values), reverse=True)
                cosine = ordered[0]
                margin = cosine - ordered[1] if len(ordered) > 1 else cosine
                return {"cos": cosine, "margin": margin, "support": support,
                        "stability": 0.5,
                        "combined": cosine * np.sqrt(max(support, 1.0))}[args.confidence]
        if args.missing_confidence == "support":
            return float(support)
        return 0.0

    classes = [str(name) for name in load_taxonomy().canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    result = {}
    named_predictions = 0
    blob_predictions = 0
    total_predictions = 0
    for threshold in (0.25, 0.50):
        ranked: dict[str, list[tuple[float, int]]] = {}
        gt_totals: dict[str, int] = {}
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
            for name in gt_classes.values():
                if name is None:
                    continue
                key = canonical(name)
                gt_totals[key] = gt_totals.get(key, 0) + 1

            scored = []
            for value in sorted(set(labels[labels >= 0].tolist())):
                members = labels == value
                entry = payload["instances"].get(str(value), {})
                name = canonical(entry.get("class", ""))
                blob = entry.get("rescue_blob")
                has_naming = (scene, value) in naming_rows
                has_blob = (blob is not None
                            and str(blob) in (blob_scores.get(scene) or {}))
                total_predictions += 1
                named_predictions += int(has_naming)
                blob_predictions += int(has_blob and not has_naming)
                scored.append((confidence_of((scene, value),
                                             float(np.count_nonzero(members)), scene, blob),
                               value, members, name))
            scored.sort(key=lambda item: -item[0])

            # all (prediction, ground truth) pairs above the threshold, then a greedy
            # one-to-one pass in descending confidence: a second prediction on an already
            # taken object is a false positive rather than another true positive
            pairs = []
            for score, value, members, _ in scored:
                for instance in np.unique(truth[members]).tolist():
                    if instance <= 0:
                        continue
                    own = truth == instance
                    shared = int(np.count_nonzero(own & members))
                    union = (int(np.count_nonzero(own)) + int(np.count_nonzero(members))
                             - shared)
                    iou = shared / max(union, 1)
                    if iou >= threshold:
                        pairs.append((score, value, instance))
            pairs.sort(key=lambda item: -item[0])
            taken_gt, matched = set(), {}
            for _, value, instance in pairs:
                if instance in taken_gt or value in matched:
                    continue
                taken_gt.add(instance)
                matched[value] = instance
            predicted_class = {value: name for _, value, _, name in scored}
            for score, value, _, name in scored:
                instance = matched.get(value)
                true_positive = (instance is not None
                                 and predicted_class[value] == canonical(
                                     gt_classes.get(instance, "")))
                ranked.setdefault(name, []).append((score, int(true_positive)))

        per_class = {name: average_precision(values, gt_totals.get(name, 0))
                     for name, values in ranked.items() if gt_totals.get(name, 0) > 0}
        for name, total in gt_totals.items():
            if total > 0:
                per_class.setdefault(name, 0.0)
        result[f"AP{int(threshold * 100)}"] = (
            round(float(np.mean(list(per_class.values()))), 4) if per_class else 0.0)
        result[f"AP{int(threshold * 100)}_classes"] = len(per_class)
        result[f"AP{int(threshold * 100)}_gt"] = sum(gt_totals.values())
    result["naming_coverage"] = (round(named_predictions / total_predictions, 4)
                                 if total_predictions else 0.0)
    result["confidence_coverage"] = (round((named_predictions + blob_predictions)
                                           / total_predictions, 4)
                                     if total_predictions else 0.0)
    result["named_predictions"] = named_predictions
    result["blob_predictions"] = blob_predictions
    result["total_predictions"] = total_predictions
    result["confidence"] = args.confidence
    result["missing_confidence"] = args.missing_confidence
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
