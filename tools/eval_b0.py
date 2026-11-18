"""Evaluate saved B0 predictions with the project's ScanNet200-SAGA20 protocol.

Builds the manifest that ``category_priors.evaluator.evaluate_manifest`` wants
(one entry per scene), runs it, and prints the aggregate numbers next to the
recorded 48-scene reference (B0 = 4.8225%, B1 = 5.616%, historical10).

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
from category_priors.evaluator import (  # noqa: E402
    HISTORICAL_10_OVERLAPS,
    SCANNET_OFFICIAL_OVERLAPS,
    evaluate_manifest,
)
from category_priors.taxonomy import load_taxonomy  # noqa: E402

REFERENCE_PATH = ROOT / "configs/baseline/reference.json"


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
    parser.add_argument("--condition", choices=("B0", "B1"), default="B0")
    parser.add_argument("--profile", choices=("historical10", "official9"), default="historical10")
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

    overlaps = (HISTORICAL_10_OVERLAPS if args.profile == "historical10"
                else SCANNET_OFFICIAL_OVERLAPS)
    result = evaluate_manifest(manifest_path, load_taxonomy(), args.report,
                               radius_m=args.mlp, min_region_size=args.min_region_size,
                               overlaps=overlaps)
    aggregate = result["aggregate"]
    shown = {k: round(v, 6) for k, v in aggregate.items() if v is not None}
    print(json.dumps({"profile": args.profile, "condition": args.condition,
                      "mapped_scenes": len(entries), "missing": len(missing),
                      "metrics": shown}, ensure_ascii=False))

    reference_payload = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    reference = reference_payload["reference"].get(args.condition)
    if reference is not None and reference["profile"] == args.profile:
        metric = ("historical_map_50_95" if args.profile == "historical10"
                  else "map_50_90")
        value = aggregate.get(metric)
        expected = reference.get("map_50_95", reference.get("map_50_90"))
        print(f"reference={expected} actual={value} tolerance={reference['tolerance']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
