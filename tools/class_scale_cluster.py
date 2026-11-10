"""Re-cluster each class's pooled Gaussians in a space normalised by that class's own size.

The pipeline measures every class in one unit -- metres, after the global unit-cube scaling
of ``tools/scale_adaptive_cluster.py`` -- so "how far apart is far" is the same number for a
socket and for a wall. The priors say otherwise: the same 5 cm is half a cup and noise on a
table. A region already carries a class hypothesis ``c``, so that class's typical object
size ``r_c`` is the unit its distances should be measured in:

    z_i = [ lambda_f * f_i , lambda_x * x_i / r_c ]

with ``f_i`` the L2-normalised contrastive feature and ``x_i`` the coordinate in metres.
Since ``||z_i - z_j||^2 = lambda_f^2 (2 - 2 cos) + lambda_x^2 ||x_i - x_j||^2 / r_c^2``, the
Euclidean metric of ``z`` ranks pairs by the connection strength
``(1 - cos) + lambda_x ||x_i - x_j|| / r_c``: the spatial term counts "how many of this
class's objects apart are these two Gaussians", and HDBSCAN's density ordering -- which
points belong to one object -- is the one that formula describes.

``r_c`` is the prior's typical longest axis, ``exp(max(log_dimensions_mean[c]))``. The
metric priors store their rows longest-first, so this is the edge ``tools/host_split.py``
measures candidate extents against; a class without a measured row (``valid`` false, or
outside the vocabulary after ``ALIAS``) uses the scene's median ``r_c``.

Two controls make the mechanism testable: ``global`` gives every class that median (the
"generic rule" arm), and ``shuffle`` permutes the same radii across the scene's classes (the
mismatched-prior arm -- every scale is still in play, only the pairing is destroyed).

    python tools/class_scale_cluster.py --predictions ../outputs/merged_a0 \
        --scenes ../scenes6f.json --xyz-root <scannet-saga> --scale-mode class \
        --priors configs/baseline/metric-priors-train-v2.json --out ../outputs/class_scale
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

from category_priors.class_posterior import ALIAS  # noqa: E402
from tools.class_cluster import class_groups  # noqa: E402
from tools.scale_adaptive_cluster import (FEATURE_PREFIX, normalize_rows,  # noqa: E402
                                          read_ply_features)

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
DEFAULT_FEATURES = "saga_amg/contrastive_feature_point_cloud.ply"
DEFAULT_SAMPLE = 20000


def prior_name(class_name: str) -> str:
    """The priors' row for a predicted class name (socket -> power outlet)."""
    return ALIAS.get(class_name.lower(), class_name.lower())


def prior_scales(path: Path) -> dict[str, float]:
    """Every measured class's ``r_c`` in metres: its typical longest axis.

    ``log_dimensions_mean`` holds log metres per principal axis, longest first, so ``exp``
    of the largest entry is the typical longest edge. Rows the priors never measured
    (``valid`` false) carry no scale and stay out instead of becoming ``exp(0)``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    means = np.asarray(payload["log_dimensions_mean"], dtype=np.float64)
    valid = np.asarray(payload.get("valid", np.ones(len(means), dtype=bool)), dtype=bool)
    names = [str(name).lower() for name in payload["class_names"]]
    keep = valid & np.isfinite(means).all(axis=1)
    return {names[row]: float(np.exp(means[row].max())) for row in np.flatnonzero(keep)}


def radius_table(scales: dict[str, float], classes, mode: str = "class",
                 seed: int = 0) -> dict[str, float]:
    """The radius each of this scene's classes is normalised by, in metres.

    ``class`` keeps every class's own ``r_c``; ``global`` gives them all the scene's median
    ``r_c``; ``shuffle`` keeps the same multiset of radii and permutes it across the
    scene's classes, so the prior distribution survives and only the pairing does not.
    A class without a prior row uses the same median in every mode.
    """
    known = {name: scales[prior_name(name)] for name in classes if prior_name(name) in scales}
    shared = float(np.median(list(known.values()) or list(scales.values())))
    if mode == "global":
        return {name: shared for name in classes}
    if mode == "shuffle":
        names = sorted(known)
        values = np.asarray([known[name] for name in names], dtype=np.float64)
        order = np.random.default_rng(seed).permutation(len(names))
        known = dict(zip(names, values[order].tolist()))
    return {name: known.get(name, shared) for name in classes}


def joint_space(features: np.ndarray, xyz: np.ndarray, radius: float, lambda_f: float,
                lambda_x: float) -> np.ndarray:
    """``z = [lambda_f * f, lambda_x * x / r]``: unit features, metres in class radii."""
    return np.concatenate([lambda_f * features, lambda_x * xyz / max(float(radius), 1e-6)],
                          axis=1)


def subclusters(values: np.ndarray, members: np.ndarray, threshold: int, sample: int,
                rng) -> list[np.ndarray]:
    """HDBSCAN inside one class's joint space, keeping the clusters that reach ``threshold``.

    HDBSCAN on a whole pool costs minutes per class per scene, so a large pool is fitted on
    a sample and every point assigned to the nearest centre of the *same* joint space -- the
    two-step rule ``class_cluster.subclusters`` uses; ``min_cluster_size`` is scaled to the
    sample, but a kept cluster is judged on its full member count. HDBSCAN reports nothing
    when the pool *is* the root cluster, the case of a class with one object in the scene
    (and of a scale so large that everything fuses); the pool is then kept as one instance
    when it reaches ``threshold`` -- ``allow_single_cluster`` stays off, as everywhere in
    the pipeline, so a genuinely split pool is never silently fused back together.
    """
    from hdbscan import HDBSCAN

    work = values
    if len(values) > sample:
        work = values[rng.choice(len(values), sample, replace=False)]
    fitted = max(2, int(round(threshold * len(work) / len(values))))
    labels = HDBSCAN(min_cluster_size=fitted, min_samples=fitted,
                     metric="euclidean").fit_predict(work)
    centres = [work[labels == value].mean(axis=0) for value in np.unique(labels) if value >= 0]
    if not centres:
        return [members] if len(values) >= threshold else []
    bank = np.stack(centres)
    assignment = np.empty(len(values), dtype=np.int64)
    step = max(4096, min(200_000, int(6e7 / len(bank))))
    for start in range(0, len(values), step):
        block = values[start:start + step]
        distance = ((block * block).sum(axis=1)[:, None] - 2.0 * block @ bank.T
                    + (bank * bank).sum(axis=1)[None, :])
        assignment[start:start + step] = distance.argmin(axis=1)
    pieces = [members[assignment == index] for index in range(len(bank))]
    return [piece for piece in pieces if len(piece) >= threshold]


def box_corners(points: np.ndarray) -> list[float]:
    """The 24 floats a prediction entry's ``bbox`` holds."""
    low, high = points.min(axis=0), points.max(axis=0)
    return [float(value) for x in (low[0], high[0]) for y in (low[1], high[1])
            for z in (low[2], high[2]) for value in (x, y, z)]


def recluster(payload: dict, xyz: np.ndarray, features: np.ndarray,
              scales: dict[str, float], *, scale_mode: str = "class", lambda_f: float = 1.0,
              lambda_x: float = 1.0, min_frac: float = 0.5,
              sample: int = DEFAULT_SAMPLE, seed: int = 0) -> tuple[dict, dict]:
    """Re-cluster one scene class by class and rebuild its payload.

    Each class's instances are pooled and re-split under that class's radius; the input
    instances only contribute the class and the observed instance size, not the boundary.
    ``min_frac`` times that observed median is the floor a surviving cluster has to reach.
    """
    labels = np.asarray(payload["point_labels"], dtype=np.int64)
    groups = class_groups(labels, payload["instances"])
    radii = radius_table(scales, sorted(groups), scale_mode, seed)
    normalized = normalize_rows(np.asarray(features, dtype=np.float64))
    rng = np.random.default_rng(seed)
    rebuilt = np.full_like(labels, -1)
    entries: dict[str, dict] = {}
    report: dict[str, dict] = {}
    next_id = 0
    for name in sorted(groups):
        blocks = groups[name]
        members = np.concatenate([block for _, block in blocks])
        observed = float(np.median([len(block) for _, block in blocks]))
        threshold = max(2, int(round(min_frac * observed)))
        values = joint_space(normalized[members], xyz[members], radii[name],
                             lambda_f, lambda_x)
        score = max(float(payload["instances"][key].get("score", 0.0)) for key, _ in blocks)
        pieces = subclusters(values, members, threshold, sample, rng)
        for piece in pieces:
            rebuilt[piece] = next_id
            entries[str(next_id)] = {"bbox": box_corners(xyz[piece]), "class": name,
                                     "score": round(score, 4)}
            next_id += 1
        report[name] = {"r": round(float(radii[name]), 4), "threshold": threshold,
                        "instances_in": len(blocks), "instances_out": len(pieces)}
    rebuilt_payload = {**payload, "point_labels": rebuilt.tolist(), "instances": entries,
                       "class_scale_cluster": {"mode": scale_mode, "lambda_f": lambda_f,
                                               "lambda_x": lambda_x, "min_frac": min_frac,
                                               "per_class": report}}
    return rebuilt_payload, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="input predictions, <dir>/<scene>/output.json")
    parser.add_argument("--features", default=None,
                        help="feature PLY template, {scene} is substituted; default is "
                             f"<xyz-root>/<scene>/{DEFAULT_FEATURES}")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--lambda-f", type=float, default=1.0,
                        help="weight of the normalised feature block")
    parser.add_argument("--lambda-x", type=float, default=1.0,
                        help="weight of the spatial block, which is in class radii")
    parser.add_argument("--scale-mode", choices=("class", "global", "shuffle"),
                        default="class",
                        help="class: every class its own r_c; global: one median r_c for "
                             "all classes; shuffle: the same radii permuted across the "
                             "scene's classes")
    parser.add_argument("--seed", type=int, default=0,
                        help="the shuffle permutation and the class-pool sampling")
    parser.add_argument("--min-frac", type=float, default=0.5,
                        help="HDBSCAN min_cluster_size as this fraction of the class's "
                             "observed median instance size")
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE,
                        help="Gaussians per class used to fit HDBSCAN")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from category_priors.evaluator import load_ply_xyz

    scales = prior_scales(args.priors)
    template = args.features or str(args.xyz_root / "{scene}" / DEFAULT_FEATURES)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    used: list[float] = []
    summary = {"scenes": 0, "mode": args.scale_mode, "instances_in": 0, "instances_out": 0,
               "median_r": None}
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        xyz = load_ply_xyz(args.xyz_root / scene /
                           "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        features = read_ply_features(Path(template.format(scene=scene)), FEATURE_PREFIX)
        original = json.loads(source.read_text(encoding="utf-8"))
        payload, report = recluster(original, xyz, features, scales,
                                    scale_mode=args.scale_mode, lambda_f=args.lambda_f,
                                    lambda_x=args.lambda_x, min_frac=args.min_frac,
                                    sample=args.sample, seed=args.seed)
        target = args.out / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        summary["scenes"] += 1
        summary["instances_in"] += len(original["instances"])
        summary["instances_out"] += len(payload["instances"])
        used.extend(row["r"] for row in report.values())
        print(json.dumps({"scene": scene, "per_class": report}, ensure_ascii=False), flush=True)
    summary["median_r"] = round(float(np.median(used)), 4) if used else None
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
