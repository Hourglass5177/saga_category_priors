"""Pick, per object, which of two segmentation scales to believe, using the size prior.

The fine pass (1.5 m tiles) finds small objects but shreds big ones; the coarse pass (3.5 m)
is the opposite. Where the two disagree about the same Gaussians we have to choose, and the
tie-breaker is the category size prior: keep the interpretation under which the instance's
principal extents look more like some real class.

    python tools/prior_select.py --fine ../outputs/merged_a0 --coarse ../outputs/tile3.5_amg \
        --scenes ../scratch/scenes6f.json --xyz-root <saga-root> \
        --priors configs/baseline/metric-priors-train-v2.json --output ../outputs/prior_selected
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


def principal_extents(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.zeros(3)
    centred = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ axes.T
    return projected.max(axis=0) - projected.min(axis=0)


def best_geometry_loglik(points: np.ndarray, priors) -> float:
    """How plausible these principal extents are under the best-fitting class."""
    from category_priors.class_posterior import gaussian_logpdf

    dims = np.sort(principal_extents(points))[::-1]
    log_dims = np.log(np.maximum(dims, 1e-4))
    return float(np.max(gaussian_logpdf(log_dims, priors.mean, priors.covariance)))


def instances_of(prediction: np.ndarray) -> dict[int, np.ndarray]:
    ids = np.unique(prediction[prediction >= 0])
    return {int(value): np.flatnonzero(prediction == value) for value in ids}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fine", type=Path, required=True)
    parser.add_argument("--coarse", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.class_posterior import load_fusion_priors
    from category_priors.evaluator import load_ply_xyz

    priors = load_fusion_priors(args.priors)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    kept_fine = replaced = 0
    for scene in scenes:
        fine_path = args.fine / scene / "output.json"
        coarse_path = args.coarse / scene / "output.json"
        if not (fine_path.is_file() and coarse_path.is_file()):
            continue
        fine_payload = json.loads(fine_path.read_text())
        coarse_payload = json.loads(coarse_path.read_text())
        fine = np.asarray(fine_payload["point_labels"], dtype=np.int64)
        coarse = np.asarray(coarse_payload["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / "output_models/point_cloud/"
                                               "iteration_30000/scene_point_cloud.ply")

        labels = coarse.copy()
        owner = {int(value): index for index, value in enumerate(sorted(instances_of(coarse)))}
        next_id = len(owner)
        instances = {str(index): coarse_payload["instances"].get(str(value), {})
                     for value, index in owner.items()}

        for fine_id, members in instances_of(fine).items():
            best_coarse, best_overlap = None, 0.0
            for coarse_id, coarse_members in instances_of(coarse).items():
                shared = int(np.count_nonzero(coarse[members] == coarse_id))
                if shared > 0 and shared / len(members) > best_overlap:
                    best_coarse, best_overlap = coarse_id, shared / len(members)
            take = best_overlap < args.overlap
            if not take and best_coarse is not None:
                coarse_members = np.flatnonzero(coarse == best_coarse)
                take = (best_geometry_loglik(xyz[members], priors)
                        > best_geometry_loglik(xyz[coarse_members], priors))
            if not take:
                continue
            labels[members] = next_id
            instances[str(next_id)] = fine_payload["instances"].get(str(fine_id), {})
            next_id += 1
            kept_fine += 1
            replaced += int(best_overlap >= args.overlap)

        payload = dict(coarse_payload)
        payload["point_labels"] = labels.tolist()
        payload["instances"] = instances
        payload["prior_select"] = {"overlap": args.overlap}
        (args.output / scene).mkdir(parents=True, exist_ok=True)
        (args.output / scene / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        print(f"{scene}: 采用细尺度 {kept_fine} 个实例", flush=True)
    print(json.dumps({"kept_fine": kept_fine, "replaced_coarse": replaced}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
