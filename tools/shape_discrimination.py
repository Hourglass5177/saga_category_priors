"""Does size knowledge identify a class once shape is modelled?

The v1 priors treat the three log-dimensions as independent, which throws shape
away. This tool measures class identification on the 48 development scenes with four
scorers built from the same ground-truth instances:

* ``marginal``   -- v1: product of three independent log-normal marginals;
* ``ratio``      -- scale-free shape only (log d2/d1, log d3/d1);
* ``joint``      -- v2: full shrunk Gaussian over the three log-dimensions;
* ``joint+prior``-- ``joint`` plus the training class frequency.

Every scorer sees the same instance extent (PCA-oriented, descending, matching the
prior's definition) and the same candidate class list, so the only difference is
what the knowledge represents.

    python tools/shape_discrimination.py --priors configs/baseline/metric-priors-train-v2.json \
        --scenes configs/baseline/phase1-scenes.json --output outputs/shape-discrimination.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALIAS = {
    "tv": "tv", "painting": "picture", "sofa": "couch", "socket": "power outlet",
    "lighting": "lamp", "switch": "light switch", "computer": "computer tower",
    "phone": "telephone", "foliage": "plant", "flower": "plant", "plant": "plant",
    "vase": "container", "robot": "machine", "key": "decoration",
    "remote": "remote", "speaker": "speaker", "cup": "cup", "lamp": "lamp",
    "trash can": "trash can", "book": "book", "door": "door", "window": "window",
    "wall": "wall", "floor": "floor", "ceiling": "ceiling", "person": "person",
    "chair": "chair", "table": "table", "cabinet": "cabinet", "bed": "bed",
    "fan": "fan", "refrigerator": "refrigerator",
}


def load_priors(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = [str(name).lower() for name in payload["class_names"]]
    valid = np.asarray(payload.get("valid", [True] * len(names)), dtype=bool)
    count = len(names)
    default_cov = np.tile(np.eye(3), (count, 1, 1))
    covariance = np.asarray(payload.get("log_dimensions_cov", default_cov), dtype=np.float64)
    default_ratio_cov = np.tile(np.eye(2), (count, 1, 1))
    ratio_cov = np.asarray(payload.get("log_ratios_cov", default_ratio_cov), dtype=np.float64)
    return {
        "names": names,
        "index": {name: position for position, name in enumerate(names)},
        "valid": valid,
        "counts": np.asarray(payload.get("counts", [1] * count), dtype=np.float64),
        "mean": np.asarray(payload["log_dimensions_mean"], dtype=np.float64),
        "std": np.asarray(payload["log_dimensions_std"], dtype=np.float64),
        "cov": covariance,
        "ratio_mean": np.asarray(payload.get("log_ratios_mean", np.zeros((count, 2))), dtype=np.float64),
        "ratio_cov": ratio_cov,
        "reliability": np.asarray(payload.get("reliability", np.ones(count)), dtype=np.float64),
    }


def gaussian_logpdf(vector: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Vectorised log density for every class; ``vector`` is one observation."""
    difference = vector[None, :] - mean
    inverse = np.linalg.pinv(covariance)
    exponent = np.einsum("ci,cij,cj->c", difference, inverse, difference)
    sign, logdet = np.linalg.slogdet(covariance)
    logdet = np.where(sign > 0, logdet, np.inf)
    return -0.5 * (exponent + logdet + vector.size * np.log(2 * np.pi))


def score_all(priors: dict, log_dims: np.ndarray) -> dict[str, np.ndarray]:
    marginal = -0.5 * np.sum(((log_dims[None, :] - priors["mean"]) / priors["std"]) ** 2
                             + np.log(2 * np.pi * priors["std"] ** 2), axis=1)
    ratio = np.array([log_dims[1] - log_dims[0], log_dims[2] - log_dims[0]])
    ratio_scores = gaussian_logpdf(ratio, priors["ratio_mean"], priors["ratio_cov"])
    joint = gaussian_logpdf(log_dims, priors["mean"], priors["cov"])
    frequency = np.log(np.maximum(priors["counts"], 1.0) / max(priors["counts"].sum(), 1.0))
    return {"marginal": marginal, "ratio": ratio_scores, "joint": joint,
            "marginal+prior": marginal + frequency, "ratio+prior": ratio_scores + frequency,
            "joint+prior": joint + frequency}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--priors", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-support", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy

    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]
    priors = load_priors(args.priors)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]

    rows = []
    for scene in scenes:
        root = args.saga_root / scene
        gt_path = args.gt / f"{scene}.npz"
        ply = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius,
                                                   workers=-1)
        mapped = np.isfinite(distance)
        instance = np.zeros(len(xyz), dtype=np.int64)
        instance[mapped] = ground.instance[nearest[mapped]]
        semantic = np.full(len(xyz), -1, dtype=np.int64)
        semantic[mapped] = ground.semantic[nearest[mapped]]
        for value in [int(v) for v in np.unique(instance) if v > 0]:
            own = np.flatnonzero(instance == value)
            if len(own) < args.min_support:
                continue
            labels = np.unique(semantic[own])
            labels = labels[labels >= 0]
            if not len(labels):
                continue
            alias = ALIAS.get(canonical[int(labels[0])], canonical[int(labels[0])])
            target = priors["index"].get(alias)
            if target is None:
                continue
            centred = xyz[own] - xyz[own].mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            projected = centred @ vt.T
            extents = np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]
            log_dims = np.log(np.maximum(extents, 1e-4))
            scores = score_all(priors, log_dims)
            entry = {"scene": scene, "instance": value, "support": int(len(own)),
                     "class": alias, "extent_m": float(np.linalg.norm(extents)),
                     "extents_m": [round(float(v), 4) for v in extents]}
            for name, values in scores.items():
                masked = np.where(priors["valid"], values, -np.inf)
                entry[f"rank_{name}"] = int(np.argsort(-masked).tolist().index(target))
            rows.append(entry)
        print(f"{scene}: {len(rows)}", flush=True)

    summary = {}
    for scorer in ("marginal", "ratio", "joint", "marginal+prior", "ratio+prior", "joint+prior"):
        ranks = np.array([row[f"rank_{scorer}"] for row in rows])
        if not len(ranks):
            continue
        summary[scorer] = {"n": int(len(ranks)),
                           "top1": round(float((ranks == 0).mean()), 4),
                           "top5": round(float((ranks < 5).mean()), 4),
                           "median_rank": float(np.median(ranks))}
        for name, (low, high) in (("<1500", (0, 1500)), ("1500-5000", (1500, 5000)),
                                  (">=5000", (5000, 10 ** 12))):
            subset = [row[f"rank_{scorer}"] for row in rows if low <= row["support"] < high]
            if subset:
                subset_ranks = np.array(subset)
                summary[scorer][f"top1_{name}"] = round(float((subset_ranks == 0).mean()), 4)
                summary[scorer][f"n_{name}"] = int(len(subset))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "rows": rows},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
