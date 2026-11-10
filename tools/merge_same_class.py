"""Merge fragments of one object under a single class hypothesis.

CLIP names every predicted instance on its own, so each fragment of a broken object gets
the class that fits *that fragment*: the lower half of a chair is table-sized and becomes
``table``, the upper half becomes ``cabinet``. Merging pairwise and then keeping one of the
two names -- or voting by member count -- hands the object's identity to that naming noise,
and any prior test built on top of it measures the noise instead of the prior.

Here a pair is evaluated under **one** class ``c``: the union must be at least as plausible
a ``c`` as the better of the two fragments, by the metric size prior's log-likelihood, plus
``--plausibility-margin``. A merge therefore has to repair the shape the prior expects;
pieces whose union is a worse object under ``c`` stay apart. Adjacency is geometric only --
bounding spheres closer than ``--distance`` -- and merges are transitive through a
union-find. ``--require-same-class`` is the treatment arm; without it the class veto is
dropped and the larger fragment supplies ``c``, which makes the rule purely geometric.

    python tools/merge_same_class.py --predictions outputs/naming_clip_all26 \
        --scenes ../scenes_small.json --xyz-root <scannet-saga> --require-same-class \
        --out outputs/merged_same_class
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

from category_priors.class_posterior import ALIAS, gaussian_logpdf  # noqa: E402
from tools.merge_candidates import UnionFind  # noqa: E402
from tools.seed_proposer import pca_extents  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
RADIUS_QUANTILE = 0.9


def size_loglik(points: np.ndarray, class_name: str, priors) -> float:
    """Log-likelihood of one body's principal extents under one class size prior.

    The class name is CLIP's, the prior's rows are named with the taxonomy's synonyms,
    so the alias table that the fusion already uses locates the row.
    """
    log_dims = np.log(np.maximum(pca_extents(points), 1e-4))
    name = ALIAS.get(class_name.lower(), class_name.lower())
    if name not in priors.names:
        return None           # the prior never measured this class, so it carries no evidence
    row = priors.names.index(name)
    return float(gaussian_logpdf(log_dims, priors.mean, priors.covariance)[row])


def bounding_spheres(points: dict[int, np.ndarray]) -> tuple[dict, dict]:
    """Where a fragment is: its centroid, and the 90th-percentile member distance."""
    centres = {instance: body.mean(axis=0) for instance, body in points.items()}
    radii = {instance: float(np.quantile(np.linalg.norm(body - centres[instance], axis=1),
                                         RADIUS_QUANTILE))
             for instance, body in points.items()}
    return centres, radii


def merge_instances(payload: dict, xyz: np.ndarray, priors, distance: float,
                    require_same_class: bool, margin: float) -> tuple[dict, int]:
    """Rewrite one scene's prediction with the same-class merge applied."""
    labels = np.asarray(payload["point_labels"], dtype=np.int64)
    instances = {int(key): value for key, value in payload["instances"].items()}
    ids = sorted(instances)
    points = {instance: xyz[labels == instance] for instance in ids}
    classes = {instance: str(instances[instance]["class"]) for instance in ids}
    centres, radii = bounding_spheres(points)

    likelihood: dict[tuple[int, str], float] = {}

    def loglik(instance: int, class_name: str) -> float:
        key = (instance, class_name)
        if key not in likelihood:
            likelihood[key] = size_loglik(points[instance], class_name, priors)
        return likelihood[key]

    union = UnionFind(len(ids))
    merged_pairs = 0
    for left, first in enumerate(ids):
        for right in range(left + 1, len(ids)):
            second = ids[right]
            if require_same_class and classes[first] != classes[second]:
                continue
            if np.linalg.norm(centres[first] - centres[second]) > (
                    radii[first] + radii[second] + distance):
                continue
            # the larger fragment carries the hypothesis: it is the body the small one is
            # evidence for
            big, small = ((first, second) if len(points[first]) >= len(points[second])
                          else (second, first))
            class_name = classes[big]
            body = np.concatenate([points[big], points[small]])
            merged_likelihood = size_loglik(body, class_name, priors)
            if merged_likelihood is None:
                continue          # no size statistics for this class: do not merge on a guess
            if merged_likelihood < max(
                    loglik(big, class_name), loglik(small, class_name)) + margin:
                continue
            if union.find(left) != union.find(right):
                union.union(left, right)
                merged_pairs += 1

    groups: dict[int, list[int]] = defaultdict(list)
    for position, instance in enumerate(ids):
        groups[union.find(position)].append(instance)

    new_labels = np.full_like(labels, -1)
    rebuilt: dict[str, dict] = {}
    for new_id, group in enumerate(sorted(groups.values(), key=min)):
        base = max(group, key=lambda instance: len(points[instance]))
        rebuilt[str(new_id)] = {**instances[base], "class": classes[base],
                                "merged_from": group}
        members = np.concatenate([np.flatnonzero(labels == instance) for instance in group])
        new_labels[members] = new_id

    return {**payload, "point_labels": new_labels.tolist(), "instances": rebuilt}, merged_pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--distance", type=float, default=0.05,
                        help="metres a pair's bounding spheres may be apart")
    parser.add_argument("--require-same-class", action="store_true",
                        help="never merge instances whose CLIP names differ")
    parser.add_argument("--plausibility-margin", type=float, default=0.0,
                        help="log-likelihood the union must beat the better fragment by")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from category_priors.class_posterior import load_fusion_priors
    from category_priors.evaluator import load_ply_xyz

    priors = load_fusion_priors(args.priors)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.out.mkdir(parents=True, exist_ok=True)

    stats = {"scenes": 0, "merged_pairs": 0, "instances_before": 0, "instances_after": 0}
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        xyz = load_ply_xyz(args.xyz_root / scene /
                           "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        payload = json.loads(source.read_text(encoding="utf-8"))
        merged, pairs = merge_instances(payload, xyz, priors, args.distance,
                                        args.require_same_class, args.plausibility_margin)
        target = args.out / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(merged), encoding="utf-8")
        before, after = len(payload["instances"]), len(merged["instances"])
        stats["scenes"] += 1
        stats["merged_pairs"] += pairs
        stats["instances_before"] += before
        stats["instances_after"] += after
        print(f"{scene}: {before} -> {after} ({pairs} pairs)", flush=True)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
