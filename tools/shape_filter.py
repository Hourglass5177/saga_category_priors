"""Drop predicted instances whose shape says they are not objects.

Measured earlier on the 48 development scenes: a set of local PCA shape descriptors
separates real instances from junk clusters at AUC 0.751 (scattering + planarity +
support), while the size prior managed only 0.463 on the same task. The pipeline has
never used the shape signal to *reject* anything, so this is the cheapest untried
lever: an instance that is a flat sheet (a wall or floor patch) has near-zero
scattering, and dropping it should raise precision without touching the objects.

The threshold is calibrated on ground-truth instances only -- keep the value that
retains a chosen fraction of true objects -- so the operating point does not depend on
the metric we then report.

    python tools/shape_filter.py --predictions outputs/full/a0 --scenes scenes48.json \
        --saga-root <root> --gt outputs/gt --keep 0.9 --output outputs/full/a0shape
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def shape_of(points: np.ndarray) -> dict:
    centred = points - points.mean(axis=0)
    covariance = centred.T @ centred / max(len(points), 1)
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1] + 1e-12
    return {"linearity": float((eigenvalues[0] - eigenvalues[1]) / eigenvalues[0]),
            "planarity": float((eigenvalues[1] - eigenvalues[2]) / eigenvalues[0]),
            "scattering": float(eigenvalues[2] / eigenvalues[0])}


def calibrate(scenes, gt_root, saga_root, min_support: int) -> np.ndarray:
    """Scattering values of ground-truth objects, used to choose the threshold."""
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    values = []
    for scene in scenes:
        gt_path = gt_root / f"{scene}.npz"
        ply = saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        for value in np.unique(truth):
            if value <= 0:
                continue
            own = np.flatnonzero(truth == value)
            if len(own) < min_support:
                continue
            values.append(shape_of(xyz[own])["scattering"])
    return np.asarray(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep", type=float, default=0.9,
                        help="fraction of ground-truth objects the threshold must retain")
    parser.add_argument("--scattering-threshold", type=float, default=None,
                        help="override the calibrated threshold")
    parser.add_argument("--min-support", type=int, default=30)
    args = parser.parse_args()

    from category_priors.evaluator import load_ply_xyz

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if args.scattering_threshold is not None:
        threshold = float(args.scattering_threshold)
        value_source = "override"
    else:
        values = calibrate(scenes, args.gt, args.saga_root, args.min_support)
        if not len(values):
            raise SystemExit("no ground-truth instances to calibrate on")
        threshold = float(np.quantile(values, 1.0 - args.keep))
        value_source = f"gt_q{1.0 - args.keep:.2f}"

    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"threshold": round(threshold, 5), "source": value_source,
               "keep_gt_fraction": args.keep, "scenes": [], "kept": 0, "dropped": 0}
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (source.is_file() and ply.is_file()):
            continue
        payload = json.loads(source.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"], dtype=np.int64).copy()
        xyz = load_ply_xyz(ply)
        kept, dropped = [], []
        for key, record in payload["instances"].items():
            own = np.flatnonzero(labels == int(key))
            if len(own) < args.min_support:
                dropped.append(int(key))
                labels[own] = -1
                continue
            if shape_of(xyz[own])["scattering"] >= threshold:
                kept.append(key)
            else:
                dropped.append(int(key))
                labels[own] = -1
        payload["point_labels"] = labels.tolist()
        payload["instances"] = {key: value for key, value in payload["instances"].items()
                                if key in set(kept)}
        target = args.output / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        summary["kept"] += len(kept)
        summary["dropped"] += len(dropped)
        summary["scenes"].append({"scene": scene, "kept": len(kept), "dropped": len(dropped)})
    (args.output / "filter-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("threshold", "source", "kept", "dropped")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
