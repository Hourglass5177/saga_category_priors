"""Evaluate saved B0 predictions with the project's ScanNet200-SAGA20 protocol.

Builds the manifest that ``category_priors.evaluator.evaluate_manifest`` wants
(one entry per scene), runs it, and prints the aggregate numbers next to the
recorded 48-scene reference (mAP50:95 = 5.452%).

    python tools/eval_b0.py --outputs /root/autodl-tmp/outputs/b0-20261029 \
        --gt /root/autodl-tmp/outputs/b0-20261029/gt \
        --saga-root /root/autodl-tmp/saga/data/scannet-saga \
        --scenes configs/baseline/phase1-scenes.json \
        --report /root/autodl-tmp/outputs/b0-20261029/evaluation.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from category_priors.evaluator import HISTORICAL_10_OVERLAPS, evaluate_manifest  # noqa: E402
from category_priors.taxonomy import load_taxonomy  # noqa: E402

REFERENCE = {"source": "results/category_priors_phase1/confirmatory_analysis.json",
             "condition": "B0-legacy", "metric": "historical_map_50_95",
             "value": 0.0545234117003063, "tolerance": 0.0005}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, required=True, help="dir holding <scene>/output.json")
    parser.add_argument("--gt", type=Path, required=True, help="dir holding <scene>.npz")
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mlp", type=float, default=0.05, help="gaussian->gt radius")
    parser.add_argument("--min-region-size", type=int, default=100)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    entries, missing = [], []
    for scene in scenes:
        output = args.outputs / scene / "output.json"
        gt = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (output.is_file() and gt.is_file() and ply.is_file()):
            missing.append(scene)
            continue
        entries.append({"scene_id": scene,
                        "gt_npz": str(gt.resolve()),
                        "output_json": str(output.resolve()),
                        "gaussian_ply": str(ply.resolve()),
                        "gaussian_to_gt_transform": [[1, 0, 0, 0], [0, 1, 0, 0],
                                                     [0, 0, 1, 0], [0, 0, 0, 1]]})
    if missing:
        print(f"skipping {len(missing)} scenes without predictions: {missing[:5]}")

    manifest = {"schema_version": 1.0, "kind": "evaluation_manifest",
                "minimum_mapped_fraction": 0.90, "scenes": entries}
    manifest_path = args.report.parent / "evaluation-manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    result = evaluate_manifest(manifest_path, load_taxonomy(), args.report,
                               radius_m=args.mlp, min_region_size=args.min_region_size,
                               overlaps=HISTORICAL_10_OVERLAPS)
    aggregate = result["aggregate"]
    shown = {k: round(v, 6) for k, v in aggregate.items() if v is not None}
    print(json.dumps(shown, ensure_ascii=False))
    reference = aggregate.get(REFERENCE["metric"])
    print(f"scenes={len(entries)} {REFERENCE['metric']}="
          f"{reference if reference is None else round(reference, 6)} "
          f"reference={REFERENCE['value']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
