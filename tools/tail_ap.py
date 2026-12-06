"""Score an arm with the project protocol, overall and on the long tail only.

Two numbers are produced from one prediction directory:

``overall``
    the project's ScanNet200-SAGA20 AP over the unfiltered ground truth, so a
    long-tail gain cannot hide an overall regression.
``tail``
    the same AP computed against a ground-truth copy that has every non-tail
    instance turned into void (see ``tools/make_tail_gt.py``). Predictions that
    fall on the excluded instances are neither true nor false positives, which
    is the AP_small convention.

The long-tail denominator is small (109 of the 121 low-support instances clear
``min_region_size``), so a scene-level bootstrap interval is reported next to
every estimate instead of a bare point value.

    python tools/tail_ap.py --predictions outputs/full/a0 --gt outputs/gt \
        --gt-tail outputs/gt-tail-support1500 --saga-root <root> \
        --scenes configs/baseline/phase1-scenes.json --profile historical10 \
        --bootstrap 50 --output outputs/tail-ap/a0.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROFILES = {"official9": None, "historical10": None}


def _overlaps(profile: str):
    from category_priors.evaluator import HISTORICAL_10_OVERLAPS, SCANNET_OFFICIAL_OVERLAPS

    if profile == "official9":
        return SCANNET_OFFICIAL_OVERLAPS
    if profile == "historical10":
        return HISTORICAL_10_OVERLAPS
    raise ValueError(f"unknown profile: {profile}")


def load(gt_dir: Path, prediction_dir: Path, saga_root: Path, scenes: list[str],
         radius: float, min_mapped: float = 0.90) -> tuple[list, list, list[str]]:
    """Load GT and predictions once so the bootstrap only re-runs the AP loop."""
    from category_priors.evaluator import (load_ground_truth_npz, saga_scene_predictions)
    from category_priors.taxonomy import load_taxonomy

    taxonomy = load_taxonomy()
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    ground_truth, instances, missing = [], [], []
    for scene in scenes:
        gt_path = gt_dir / f"{scene}.npz"
        output = prediction_dir / scene / "output.json"
        ply = saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and output.is_file() and ply.is_file()):
            missing.append(scene)
            continue
        coords, gt_scene = load_ground_truth_npz(gt_path, scene)
        gt_scene = dataclasses.replace(gt_scene, coords=coords)
        scene_predictions, diagnostics = saga_scene_predictions(
            scene_id=scene, gt_coords=coords, output_json=output, gaussian_ply=ply,
            taxonomy=taxonomy, metadata_json=None, transform=identity,
            radius_m=radius, require_scores=True)
        if diagnostics["mapped_fraction"] < min_mapped:
            raise SystemExit(f"{scene}: coordinate alignment gate failed "
                             f"({diagnostics['mapped_fraction']:.3f})")
        ground_truth.append(gt_scene)
        instances.extend(scene_predictions)
    return ground_truth, instances, missing


def bootstrap(ground_truth, predictions, class_names, overlaps, min_region_size: int,
              rounds: int, seed: int = 0, size_range=None):
    """Resample scenes with replacement and repeat the whole AP computation."""
    from category_priors.evaluator import evaluate_instances

    rng = np.random.default_rng(seed)
    by_scene: dict[str, list] = {}
    for prediction in predictions:
        by_scene.setdefault(prediction.scene_id, []).append(prediction)
    count = len(ground_truth)
    values = []
    for _ in range(rounds):
        picks = rng.integers(0, count, size=count)
        sampled_gt, sampled_pred = [], []
        for repeat, index in enumerate(picks):
            scene = ground_truth[int(index)]
            tag = f"{scene.scene_id}#{repeat}"
            sampled_gt.append(dataclasses.replace(scene, scene_id=tag))
            for prediction in by_scene.get(scene.scene_id, []):
                sampled_pred.append(dataclasses.replace(prediction, scene_id=tag))
        result = evaluate_instances(sampled_gt, sampled_pred, class_names,
                                    overlaps=overlaps, min_region_size=min_region_size,
                                    size_range=size_range)
        key = result["primary_metric"]
        value = result["aggregate"].get(key)
        if value is not None:
            values.append(float(value))
    if not values:
        return None
    return {"rounds": len(values), "mean": float(np.mean(values)),
            "low": float(np.percentile(values, 2.5)),
            "high": float(np.percentile(values, 97.5))}


def score(gt_dir: Path, predictions: Path, saga_root: Path, scenes: list[str],
          profile: str, radius: float, min_region_size: int, rounds: int,
          size_range=None, min_mapped: float = 0.90):
    """AP over ``gt_dir``; with ``size_range`` (metres) it is COCO-style AP_small on the
    full GT plus point-level precision/recall (see ``evaluator.point_metrics``)."""
    from category_priors.evaluator import evaluate_instances, point_metrics
    from category_priors.taxonomy import load_taxonomy

    taxonomy = load_taxonomy()
    overlaps = _overlaps(profile)
    ground_truth, predicted, missing = load(gt_dir, predictions, saga_root, scenes, radius,
                                            min_mapped)
    if not ground_truth:
        raise SystemExit("no scene could be loaded")
    result = evaluate_instances(ground_truth, predicted, taxonomy.canonical_classes,
                                overlaps=overlaps, min_region_size=min_region_size,
                                size_range=size_range)
    key = result["primary_metric"]
    interval = (bootstrap(ground_truth, predicted, taxonomy.canonical_classes, overlaps,
                          min_region_size, rounds, size_range=size_range)
                if rounds > 0 else None)
    counted = sum(int(value["gt_instances"]) for value in result["per_class"].values())
    return {
        "profile": profile,
        "primary_metric": key,
        "value": result["aggregate"].get(key),
        "ap50": result["aggregate"].get("map_0.50"),
        "ap25": result["aggregate"].get("map_0.25"),
        "per_class_mean": result["aggregate"].get(key),
        "gt_instances_counted": counted,
        "scenes_used": len(ground_truth),
        "scenes_missing": missing,
        "bootstrap": interval,
        "size_range_m": result.get("size_range_m"),
        "per_class": result["per_class"],
        "point_metrics": (point_metrics(ground_truth, predicted,
                                        taxonomy.canonical_classes, size_range,
                                        min_region_size=min_region_size)
                          if size_range is not None else None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True, help="full ground truth")
    parser.add_argument("--gt-tail", type=Path,
                        help="filtered ground truth; omit to skip the tail number")
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="historical10")
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-region-size", type=int, default=100)
    parser.add_argument("--small-diag", type=float, default=None,
                        help="also report COCO-style AP_small on the full GT: objects whose "
                             "PCA box diagonal is <= this many metres (frozen value: "
                             "evaluation_strata.json small_instance.threshold_m)")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="scene-resampling rounds for the confidence interval")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    report = {"predictions": str(args.predictions), "profile": args.profile,
              "min_region_size": args.min_region_size}
    report["overall"] = score(args.gt, args.predictions, args.saga_root, scenes,
                              args.profile, args.radius, args.min_region_size,
                              args.bootstrap)
    if args.small_diag is not None:
        report["small"] = score(args.gt, args.predictions, args.saga_root, scenes,
                                args.profile, args.radius, args.min_region_size,
                                args.bootstrap, size_range=(0.0, args.small_diag))
    if args.gt_tail is not None:
        report["tail"] = score(args.gt_tail, args.predictions, args.saga_root, scenes,
                               args.profile, args.radius, args.min_region_size,
                               args.bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {name: {"value": block["value"], "ap50": block["ap50"],
                      "gt": block["gt_instances_counted"],
                      "ci": (block["bootstrap"] or {}).get("low"),
                      "high": (block["bootstrap"] or {}).get("high")}
               for name, block in report.items() if isinstance(block, dict) and "value" in block}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
