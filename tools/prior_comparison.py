"""Does the ScanNet++ prior identify classes better than the ScanNet200 one?

The two prior files describe the same SAGA classes but come from different sources, so
comparing them is only meaningful under an identical task: the same ground-truth
instances, the same candidate class list, the same scoring rule. This tool restricts
both priors to the classes they share, scores every evaluable GT instance's oriented
box under each, and reports per-bucket accuracy.

    python tools/prior_comparison.py --v2 configs/baseline/metric-priors-train-v2.json \
        --v3 configs/baseline/scannetpp-priors-v3.json --output outputs/prior-accuracy.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(path: Path):
    from category_priors.class_posterior import load_fusion_priors
    return load_fusion_priors(path)


def score(prior, names: list[str], log_dims: np.ndarray) -> np.ndarray:
    """Geometry log-likelihood for exactly ``names``, in that order."""
    from category_priors.class_posterior import gaussian_logpdf

    full = gaussian_logpdf(log_dims, prior.mean, prior.covariance)
    index = {}
    for name, column in zip(prior.candidates, prior.prior_columns):
        index.setdefault(name, column)
    return np.asarray([full[index[name]] for name in names])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--v3", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--scenes", type=Path, default=Path("configs/baseline/phase1-scenes.json"))
    parser.add_argument("--support", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.class_posterior import ALIAS
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy

    v2 = load(args.v2)
    v3 = load(args.v3)
    common = [name for name in v2.candidates if name in set(v3.candidates)]
    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if not common:
        raise SystemExit("the two priors share no candidate class")

    rows = []
    for scene in scenes:
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)
        for value in np.unique(ground.instance):
            if value <= 0:
                continue
            mask = ground.instance == value
            valid = mask & (ground.semantic >= 0)
            if not valid.any():
                continue
            size = int(support[value]) if value < len(support) else 0
            if size < 30:
                continue
            label = canonical[int(np.bincount(ground.semantic[valid]).argmax())]
            alias = ALIAS.get(label, label)
            if alias not in common:
                continue
            own = np.flatnonzero(truth == value)
            points = xyz[own]
            centred = points - points.mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            projected = centred @ vt.T
            dims = np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]
            log_dims = np.log(np.maximum(dims, 1e-4))
            rows.append({"scene": scene, "class": alias, "support": size,
                         "v2": score(v2, common, log_dims),
                         "v3": score(v3, common, log_dims)})
        print(f"{scene}: {len(rows)}", flush=True)

    if not rows:
        raise SystemExit("no evaluable instances")

    def accuracy(key: str, subset=None) -> float:
        chosen = [row for row in rows if subset is None or subset(row)]
        if not chosen:
            return float("nan")
        hits = sum(1 for row in chosen
                   if common[int(np.argmax(row[key]))] == row["class"])
        return hits / len(chosen)

    small = lambda row: row["support"] < args.support              # noqa: E731
    targets = {"cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can"}
    target = lambda row: row["class"] in targets                   # noqa: E731

    summary = {
        "candidates": common,
        "candidate_count": len(common),
        "instances": len(rows),
        "small_instances": sum(1 for row in rows if small(row)),
        "accuracy": {
            "v2_all": round(accuracy("v2"), 4),
            "v3_all": round(accuracy("v3"), 4),
            "v2_small": round(accuracy("v2", small), 4),
            "v3_small": round(accuracy("v3", small), 4),
            "v2_target8": round(accuracy("v2", target), 4),
            "v3_target8": round(accuracy("v3", target), 4),
        },
    }
    # per-class winners, so "complementary" claims can be checked instead of asserted
    per_class = {}
    for name in common:
        members = [row for row in rows if row["class"] == name]
        if len(members) < 3:
            continue
        hits2 = sum(1 for row in members if common[int(np.argmax(row["v2"]))] == name)
        hits3 = sum(1 for row in members if common[int(np.argmax(row["v3"]))] == name)
        per_class[name] = {"n": len(members), "v2": hits2, "v3": hits3}
    summary["per_class"] = per_class
    print(json.dumps(summary["accuracy"], ensure_ascii=False, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
