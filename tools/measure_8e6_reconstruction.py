#!/usr/bin/env python3
"""Compare 8e6 reconstruction support/mapping for 120- vs 300-frame Gaussians."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.scannetpp_eval import map_gaussians_to_vertices, load_ply_xyz, TARGET_CLASSES  # noqa: E402


def measure(ply: Path, gt_path: Path, radius: float) -> dict:
    ground_truth = np.load(gt_path)
    summary = json.loads(gt_path.with_suffix(".json").read_text(encoding="utf-8"))
    names = summary["instance_classes"]
    xyz = load_ply_xyz(ply)
    index, mapped = map_gaussians_to_vertices(xyz, ground_truth["coords"], radius)
    truth = np.zeros(len(xyz), dtype=np.int64)
    gt_instance = ground_truth["instance"][index[mapped]]
    valid_gt = gt_instance >= 0
    truth[np.where(mapped)[0][valid_gt]] = gt_instance[valid_gt]
    support = np.bincount(truth, minlength=len(names))
    per_instance = []
    for instance_id in range(1, len(names)):
        name = names[instance_id]
        if name not in TARGET_CLASSES:
            continue
        members = truth == instance_id
        per_instance.append({
            "id": instance_id,
            "class": name,
            "support": int(support[instance_id]),
            "mapped_support": int(np.count_nonzero(members & mapped)),
            "representative_xyz": xyz[members].mean(axis=0).tolist() if members.any() else None,
        })
    supports = [row["support"] for row in per_instance]
    return {
        "ply": str(ply),
        "gaussians": int(len(xyz)),
        "mapped": int(mapped.sum()),
        "mapping_fraction": float(mapped.mean()),
        "targets": len(per_instance),
        "target_support_min": int(min(supports)) if supports else 0,
        "target_support_median": float(np.median(supports)) if supports else 0.0,
        "target_support_max": int(max(supports)) if supports else 0,
        "target_support_mean": float(np.mean(supports)) if supports else 0.0,
        "per_instance": per_instance,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, action="append", required=True)
    parser.add_argument("--gt", type=Path,
                        default=ROOT / "outputs/benchmark/gt_raw/8e6ff28354.npz")
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {str(path): measure(path, args.gt, args.radius) for path in args.ply}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: {k: value[k] for k in
                            ("gaussians", "mapping_fraction", "target_support_min",
                             "target_support_median", "target_support_max")}
                      for key, value in payload.items()}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
