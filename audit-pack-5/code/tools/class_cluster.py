"""Give every class its own minimum instance size in the clustering stage.

SoftGroup accepts an instance when its support reaches a per-class threshold,
``npoint_thr * class_numpoint_mean[class_id]`` with ``npoint_thr = 0.05``; on ScanNet200
the class means span 945-12056, so the smallest accepted instance is 47-603 Gaussians
depending on the class. This pipeline instead runs one ``min_cluster_size = 10`` for the
whole vocabulary, holding a socket and a wall to the same absolute floor.

The priors carry no point counts, only each class's median axis lengths, so the mean point
count follows from the scene's own density:

    density       = Gaussians in predicted instances / box that holds them
    median_volume = exp(sum(log d_c)), d_c the class's three median axis lengths
                    (the ``log_dimensions_mean`` row)
    n_c           = k * density * median_volume

``n_c`` is clipped to ``[min_floor, 2000]``, rounded, and doubled into HDBSCAN's
``min_cluster_size``: that parameter counts the members of the class's smallest instance,
not of a fragment of one.

Per scene: pool each class's instances into one point set, re-split it with HDBSCAN on the
L2-normalised contrastive features, keep the subclusters that reach ``n_c``, copy classes
outside the prior vocabulary through unchanged, and write a normal prediction directory
with contiguous ids.

    python tools/class_cluster.py --predictions ../outputs/merged_a0 \
        --scenes ../scenes6f.json --xyz-root <scannet-saga> \
        --priors configs/baseline/metric-priors-train-v2.json --out ../outputs/class_cluster
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from category_priors.class_posterior import ALIAS  # noqa: E402
from tools.scale_adaptive_cluster import (FEATURE_PREFIX, normalize_rows,  # noqa: E402
                                          read_ply_features)

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
DEFAULT_FEATURES = "saga_amg/contrastive_feature_point_cloud.ply"
MAX_THRESHOLD = 2000


def prior_row(class_name: str, priors) -> int | None:
    """The class's row in the metric priors, or ``None`` outside the vocabulary."""
    name = ALIAS.get(class_name.lower(), class_name.lower())
    return priors.names.index(name) if name in priors.names else None


def class_threshold(row: int, priors, density: float, k: float, min_floor: int) -> int:
    """Per-class minimum instance size in Gaussians (SoftGroup's per-class threshold).

    ``npoint_thr * class_numpoint_mean`` needs the class's mean point count; here that is
    the scene density times the prior's median volume. The clipped, rounded value is
    doubled for HDBSCAN's ``min_cluster_size``, which counts a whole smallest instance.
    """
    expected = k * density * float(np.prod(np.exp(priors.mean[row])))
    clipped = min(max(expected, float(min_floor)), float(MAX_THRESHOLD))
    return 2 * int(round(clipped))


def scene_density(xyz: np.ndarray, labels: np.ndarray) -> float:
    """Gaussians per cubic metre over the box that holds every predicted instance."""
    points = xyz[labels >= 0]
    return float(len(points)) / float(np.prod(points.max(axis=0) - points.min(axis=0)))


def class_groups(labels: np.ndarray, instances: dict) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Bucket each instance's Gaussians under the instance's class."""
    groups: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for key, entry in instances.items():
        members = np.flatnonzero(labels == int(key))
        if len(members):
            groups[str(entry["class"])].append((key, members))
    return groups


def subclusters(features: np.ndarray, members: np.ndarray, min_size: int,
                sample: int = 20000) -> list[np.ndarray]:
    """HDBSCAN inside one class's point set, keeping the clusters that reach ``min_size``.

    A class pool can hold hundreds of thousands of Gaussians, and HDBSCAN on that per class
    per scene costs minutes. Fitting on a sample and assigning the rest to the nearest
    cluster centre keeps the same decision at a fraction of the cost, which is also how the
    base pipeline samples for its own clustering.
    """
    from hdbscan import HDBSCAN

    pool = features[members]
    if len(pool) > sample:
        chosen = np.random.default_rng(0).choice(len(pool), sample, replace=False)
        work = pool[chosen]
    else:
        work = pool
    fitted = max(3, int(round(min_size * len(work) / len(pool))))
    labels = HDBSCAN(min_cluster_size=fitted, min_samples=fitted,
                     metric="euclidean").fit_predict(work)
    centres = [work[labels == value].mean(axis=0)
               for value in np.unique(labels) if value >= 0]
    if not centres:
        return []
    bank = np.stack(centres)
    bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-8)
    assignment = np.argmax(pool @ bank.T, axis=1)
    pieces = [members[assignment == index] for index in range(len(bank))]
    return [piece for piece in pieces if len(piece) >= min_size]


def recluster(payload: dict, xyz: np.ndarray, features: np.ndarray, priors,
              k: float, min_floor: int, sample: int = 20000) -> tuple[dict, dict]:
    """Re-cluster one scene with the per-class floor and rebuild its payload."""
    labels = np.asarray(payload["point_labels"], dtype=np.int64)
    groups = class_groups(labels, payload["instances"])
    density = scene_density(xyz, labels)
    normalized = normalize_rows(np.asarray(features, dtype=np.float64))
    rebuilt = np.full_like(labels, -1)
    entries: dict[str, dict] = {}
    per_class: dict[str, dict] = {}
    next_id = 0
    for name in sorted(groups):
        row = prior_row(name, priors)
        if row is None:
            threshold = None
            pieces = [(dict(payload["instances"][key]), members) for key, members in groups[name]]
        else:
            # SoftGroup's class_numpoint_mean is *measured* per class, not derived from
            # geometry: estimating it as density x median volume came out far too small for
            # small classes and over-split them. Take the observed median instead.
            observed = float(np.median([len(block) for _, block in groups[name]]))
            threshold = max(min_floor, int(round(k * observed)))
            members = np.concatenate([block for _, block in groups[name]])
            pieces = [({"class": name}, block)
                      for block in subclusters(normalized, members, threshold, sample)]
        per_class[name] = {"threshold": threshold, "instances_in": len(groups[name]),
                           "instances_out": len(pieces)}
        for entry, block in pieces:
            rebuilt[block] = next_id
            entries[str(next_id)] = entry
            next_id += 1
    return {**payload, "point_labels": rebuilt.tolist(), "instances": entries}, per_class


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", default=None,
                        help="feature PLY template, {scene} is substituted; default is "
                             f"<xyz-root>/<scene>/{DEFAULT_FEATURES}")
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--k", type=float, default=0.05, help="SoftGroup's npoint_thr")
    parser.add_argument("--sample", type=int, default=20000,
                        help="Gaussians per class used to fit HDBSCAN")
    parser.add_argument("--min-floor", type=int, default=4, help="floor on the point count")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from category_priors.class_posterior import load_fusion_priors
    from category_priors.evaluator import load_ply_xyz

    priors = load_fusion_priors(args.priors)
    template = args.features or str(args.xyz_root / "{scene}" / DEFAULT_FEATURES)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    summary = {"scenes": 0, "instances_in": 0, "instances_out": 0, "per_class": {}}
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        xyz = load_ply_xyz(args.xyz_root / scene /
                           "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        features = read_ply_features(Path(template.format(scene=scene)), FEATURE_PREFIX)
        payload, per_class = recluster(json.loads(source.read_text(encoding="utf-8")),
                                       xyz, features, priors, args.k, args.min_floor, args.sample)
        target = args.out / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        print(json.dumps({"scene": scene, "per_class": per_class}, ensure_ascii=False),
              flush=True)
        summary["scenes"] += 1
        for name, row in per_class.items():
            merged = summary["per_class"].setdefault(
                name, {"scenes": 0, "instances_in": 0, "instances_out": 0})
            merged["scenes"] += 1
            merged["instances_in"] += row["instances_in"]
            merged["instances_out"] += row["instances_out"]
        summary["instances_in"] += sum(row["instances_in"] for row in per_class.values())
        summary["instances_out"] += sum(row["instances_out"] for row in per_class.values())
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
