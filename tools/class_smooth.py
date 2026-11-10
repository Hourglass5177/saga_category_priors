"""Smooth SAGA features over neighbours that share their class's local structure.

The teacher's prior is that a category constrains how smooth its surfaces are. The size
half of that prior is confounded with camera distance, but a local structure statistic is
scale-free: a table top is a large flat patch, a cup handle is a thin rod. One fixed
``smooth_K`` averages the same 16 spatial neighbours for every category, which dissolves
the handle into the surface it touches. This tool weights each neighbour by how well its
local structure matches the structure typical of the centre's predicted class:

    p_i    non-planarity of a k-NN PCA of Gaussian i, ``1 - (l2 - l3) / l1`` with
           ``l1 >= l2 >= l3``: about 0 on a plane and about 1 on a thin rod (the planarity
           of ``category_knowledge/geometry.py``, sign chosen so a plane sits at zero;
           dividing by l1 keeps p bounded, so one sigma means the same across scenes,
           which the raw ``(l2 - l1) / l3`` ratio does not)
    p_c    median p_i over all members of the class's predicted instances in the scene
    w_ij   exp(-(p_j - p_c)^2 / (2 sigma^2)); 1 for every neighbour in ``generic``
    f'_i   sum_j w_ij f_j / sum_j w_ij, features unit-normalised as in
           ``get_smoothed_point_features`` (``none`` hands the input field back unchanged)

``generic`` is the class-agnostic smoothing that a fixed K already applies, so the two
arms differ only in the weight, never in the neighbourhood. Cohesion and separation reuse
``tools/feature_separability.py`` and are reported one mode at a time:

    for mode in none generic class; do
      python tools/class_smooth.py --predictions ../outputs/amgfeat_a0 \
          --scenes ../scenes6t.json --xyz-root <scannet-saga> --mode $mode \
          --out ../outputs/class-smooth/$mode --gt ../outputs/gt \
          --eval-output ../outputs/class-smooth/$mode.json
    done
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

from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from tools.feature_separability import mean_cosine, sample_rows  # noqa: E402
from tools.scale_adaptive_cluster import (FEATURE_PREFIX, normalize_rows,  # noqa: E402
                                          read_ply_features)

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
DEFAULT_GT = Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt")
DEFAULT_FEATURES = "saga_amg/contrastive_feature_point_cloud.ply"
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def neighbours_of(xyz: np.ndarray, k: int) -> np.ndarray:
    """The k nearest Gaussians of every Gaussian, itself included: an N x k index table."""
    from scipy.spatial import cKDTree

    count = min(max(int(k), 1), len(xyz))
    _, neighbours = cKDTree(xyz).query(xyz, k=count, workers=-1)
    return np.asarray(neighbours, np.int64).reshape(len(xyz), count)


def local_structure(xyz: np.ndarray, neighbours: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """Non-planarity per Gaussian: 0 for a flat patch, near 1 for a thin rod."""
    count = neighbours.shape[1]
    structure = np.empty(len(xyz), np.float64)
    for start in range(0, len(xyz), chunk):
        block = neighbours[start:start + chunk]
        centred = xyz[block] - xyz[block].mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centred, centred) / count
        eigenvalues = np.linalg.eigvalsh(covariance)           # ascending, l3 <= l2 <= l1
        planarity = ((eigenvalues[:, 1] - eigenvalues[:, 0])
                     / np.maximum(eigenvalues[:, 2], 1e-12))
        structure[start:start + chunk] = 1.0 - planarity
    return structure


def point_classes(labels: np.ndarray, instances: dict) -> tuple[np.ndarray, list[str]]:
    """The predicted class code of every Gaussian, -1 where the prediction names none."""
    names = sorted({str(entry.get("class", "")).strip().lower()
                    for entry in instances.values()} - {""})
    index = {name: position for position, name in enumerate(names)}
    codes = np.full(len(labels), -1, np.int64)
    for key, entry in instances.items():
        name = str(entry.get("class", "")).strip().lower()
        instance = int(key)
        if instance >= 0 and name:
            codes[labels == instance] = index[name]
    return codes, names


def class_structure(structure: np.ndarray, codes: np.ndarray,
                    names: list[str]) -> np.ndarray:
    """Median local structure per class, NaN where the prediction declares no member."""
    prototypes = np.full(len(names), np.nan)
    for code in range(len(names)):
        members = codes == code
        if members.any():
            prototypes[code] = float(np.median(structure[members]))
    return prototypes


def smoothing_weights(neighbours: np.ndarray, structure: np.ndarray, prototype: np.ndarray,
                      mode: str, sigma: float) -> np.ndarray:
    """Row-normalised k-neighbour weights: uniform, or Gaussian in structure distance."""
    if mode == "generic":
        weights = np.ones(neighbours.shape, np.float64)
    else:
        distance = structure[neighbours] - prototype[:, None]
        weights = np.where(np.isnan(prototype)[:, None], 1.0,
                           np.exp(-(distance ** 2) / (2.0 * sigma ** 2)))
    # Centres outside every predicted class, or with no compatible neighbour at all,
    # keep the class-agnostic neighbourhood instead of averaging to zero.
    total = weights.sum(axis=1, keepdims=True)
    weights = np.where(total > 0, weights, np.ones_like(weights))
    return weights / weights.sum(axis=1, keepdims=True)


def smooth_features(features: np.ndarray, structure: np.ndarray, neighbours: np.ndarray,
                    prototype: np.ndarray, mode: str, sigma: float,
                    chunk: int = 20_000) -> np.ndarray:
    """Smooth the feature field; ``none`` returns the input unchanged."""
    if mode == "none":
        return np.asarray(features, np.float32)
    normalized = normalize_rows(np.asarray(features, np.float64))
    weights = smoothing_weights(neighbours, structure, prototype, mode, sigma)
    smoothed = np.empty(normalized.shape, np.float32)
    for start in range(0, len(normalized), chunk):
        rows = neighbours[start:start + chunk]
        smoothed[start:start + chunk] = np.einsum(
            "nk,nkd->nd", weights[start:start + chunk], normalized[rows])
    return smoothed


def gt_instances(xyz: np.ndarray, path: Path, scene: str, radius: float = 0.05) -> np.ndarray:
    """GT instance id per Gaussian, 0 where no GT point lies within ``radius``."""
    from scipy.spatial import cKDTree

    coords, ground = load_ground_truth_npz(path, scene)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=radius,
                                              workers=-1)
    mapped = np.isfinite(distance)
    truth = np.zeros(len(xyz), np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    return truth


def separability(features: np.ndarray, xyz: np.ndarray, truth: np.ndarray,
                 ring: float = 0.10, min_support: int = 20,
                 max_points: int = 256) -> list[dict]:
    """Cohesion/separation per GT instance, with ``feature_separability.py``'s definitions.

    The ring is taken around a uniform sample of the instance, not all of its Gaussians, so
    a wall-sized instance costs the same as a cup.
    """
    from scipy.spatial import cKDTree

    normalized = normalize_rows(np.asarray(features, np.float64))
    tree = cKDTree(xyz)
    rng = np.random.default_rng(0)
    rows = []
    for value in [int(item) for item in np.unique(truth) if item > 0]:
        own = np.flatnonzero(truth == value)
        if len(own) < min_support:
            continue
        mine = sample_rows(own, max_points, rng)
        nearby = tree.query_ball_point(xyz[mine], r=ring)
        around = np.unique(np.concatenate([np.asarray(item, np.int64) for item in nearby]))
        around = around[truth[around] != value]
        if len(around) < min_support:
            continue
        theirs = sample_rows(around, max_points, rng)
        rows.append({"instance": value, "support": int(len(own)), "ring": int(len(around)),
                     "cohesion": round(mean_cosine(normalized[mine], normalized[mine]), 4),
                     "separation": round(mean_cosine(normalized[mine], normalized[theirs]), 4)})
    return rows


def separability_summary(mode: str, rows: list[dict]) -> dict:
    """One mode's comparison row; ``None`` when no GT instance qualified."""
    if not rows:
        return {"mode": mode, "instances": 0, "cohesion": None, "separation": None,
                "margin": None}
    cohesion = float(np.median([row["cohesion"] for row in rows]))
    separation = float(np.median([row["separation"] for row in rows]))
    return {"mode": mode, "instances": len(rows), "cohesion": round(cohesion, 4),
            "separation": round(separation, 4), "margin": round(cohesion - separation, 4)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="prediction directory, <dir>/<scene>/output.json")
    parser.add_argument("--features", default=None,
                        help="feature PLY template, {scene} is substituted; default is "
                             f"<xyz-root>/<scene>/{DEFAULT_FEATURES}")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT,
                        help="GT npz directory for the evaluation")
    parser.add_argument("--k", type=int, default=16, help="neighbours of the local PCA")
    parser.add_argument("--mode", choices=("none", "generic", "class"), default="class")
    parser.add_argument("--sigma", type=float, default=0.5,
                        help="width of the structure-similarity Gaussian")
    parser.add_argument("--ring", type=float, default=0.10,
                        help="metres around a GT instance that count as its support surface")
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--eval-output", type=Path, default=None,
                        help="write the cohesion/separation row here")
    parser.add_argument("--out", type=Path, required=True,
                        help="smoothed features, one <scene>.npy per scene")
    args = parser.parse_args(argv)
    if args.k < 2:
        parser.error("--k must be at least 2; a neighbourhood of one has no structure")
    if args.sigma <= 0:
        parser.error("--sigma must be positive")

    template = args.features or str(args.xyz_root / "{scene}" / DEFAULT_FEATURES)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        features = read_ply_features(Path(template.format(scene=scene)), FEATURE_PREFIX)
        payload = json.loads(source.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"], np.int64)
        if not len(features) == len(labels) == len(xyz):
            raise ValueError(f"{scene}: {len(xyz)} Gaussians, {len(features)} features, "
                             f"{len(labels)} labels; the three files must be aligned")
        stats = {"scene": scene}
        if args.mode == "none":
            smoothed = np.asarray(features, np.float32)
        else:
            neighbours = neighbours_of(xyz, args.k)
            structure = local_structure(xyz, neighbours)
            codes, names = point_classes(labels, payload["instances"])
            prototypes = class_structure(structure, codes, names)
            prototype = np.where(codes >= 0, prototypes[np.maximum(codes, 0)], np.nan)
            smoothed = smooth_features(features, structure, neighbours, prototype,
                                       args.mode, args.sigma)
            stats["classed"] = int((codes >= 0).sum())
            if len(prototypes):
                # how far the class-typical structures spread: near zero spread means the
                # class weight cannot differ from the generic one
                stats["structure_range"] = [round(float(np.nanmin(prototypes)), 3),
                                            round(float(np.nanmax(prototypes)), 3)]
        np.save(args.out / f"{scene}.npy", smoothed.astype(np.float32))
        if args.eval_output is not None:
            truth = gt_instances(xyz, args.gt / f"{scene}.npz", scene)
            rows.extend(separability(smoothed, xyz, truth, args.ring, args.min_support))
            stats["instances"] = len(rows)
        print(json.dumps(stats), flush=True)

    summary = separability_summary(args.mode, rows)
    if args.eval_output is not None:
        args.eval_output.parent.mkdir(parents=True, exist_ok=True)
        args.eval_output.write_text(
            json.dumps({**summary, "k": args.k, "sigma": args.sigma, "scenes": len(scenes),
                        "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
