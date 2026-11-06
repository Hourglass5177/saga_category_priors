"""Split suspicious baseline instances along their instance features, then gate the blocks by class size.

Two measured results decide the design.  First, the class-size windows of the
eight target classes are useless as a *seed filter*: their union covers
0.10-1.54 m, so 99.4% of the 20k mask candidates pass, and the class margin on a
candidate is worse than random (AUC 0.425).  Second, the instance features do
carry the object: k-means inside the A0 host of the 44 absorbed targets cut a
block with IoU >= 0.25 in 7 of them (book 0.47, trash can 0.42, cup 0.37).

So the priors are moved to where the candidate count is small.  Hosts are the
instances that swallowed the objects, k-means proposes a handful of blocks inside
each, and the size prior only has to accept or reject four to six blocks per host:

1. a host is suspicious when its longest principal extent is at least
   ``--min-host-ratio`` times some target class's prior diagonal;
2. its instance features are k-means clustered inside ``--local-radius`` of the
   host centroid, once per ``--ks``;
3. a block is accepted when it has enough support, is 3-D connected, and its
   longest extent lands in ``--size-window`` times a target class's diagonal; the
   class is the admitted one whose ratio sits closest to 1;
4. the host is refused -- and the split rolled back -- when its remainder would
   lose its connectivity or its size, so the baseline partition is never broken.

The tool never reads ground truth.

    python tools/host_split.py --scene scene0100_00 \
        --scene-root /mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga \
        --baseline outputs/full/a0/scene0100_00/output.json \
        --output outputs/host_split/scene0100_00
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from category_priors.class_posterior import ALIAS, load_fusion_priors  # noqa: E402
from tools.recovery_core import components_ratio, largest_component  # noqa: E402

TARGET_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")
DIMENSION_FLOOR_M = 1e-4


@dataclass(frozen=True)
class SplitConfig:
    """Every knob of one split pass, so tests can drive it without argparse."""

    classes: tuple[str, ...] = TARGET_CLASSES
    min_host_ratio: float = 2.5
    ks: tuple[int, ...] = (2, 3, 4, 6)
    part_min_support: int = 50
    part_connectivity: float = 0.5
    part_voxel: float = 0.02
    size_window: tuple[float, float] = (0.5, 2.0)
    max_hosts: int = 200
    local_radius: float = 1.5
    min_host_support: int = 200
    remainder_connectivity: float = 0.7
    remainder_min_support: int = 100


@dataclass(frozen=True)
class TargetPrior:
    """One target class as it appears in the ScanNet200 size priors."""

    name: str
    column: int
    diagonal: float
    longest_extent: float


@dataclass(frozen=True)
class SplitPart:
    """One block accepted out of a host."""

    host: int
    members: np.ndarray
    class_name: str
    size_ratio: float
    score: float


@dataclass(frozen=True)
class SplitResult:
    labels: np.ndarray
    instances: dict[str, dict]
    stats: dict
    parts: list[SplitPart]


def target_table(priors, classes=TARGET_CLASSES) -> list[TargetPrior]:
    """Map the requested classes onto their columns in the ScanNet200 priors.

    The pipeline's vocabulary is 32 names and the priors file has 200, so the
    match goes through ``ALIAS`` (socket -> power outlet, switch -> light switch,
    phone -> telephone).  The block's longest principal extent is compared against
    ``exp(mean[0])``, the class's *typical longest edge*: the diagonal is the norm of
    all three axes, so comparing an edge to it over-reports every class by 40-90%
    and lets surface-sized blocks pass as small objects.  A class missing from the
    priors file is skipped instead of being scored with a zero prior.
    """
    names = [str(name).lower() for name in priors.names]
    rows = []
    for name in classes:
        source = ALIAS.get(name, name)
        if source not in names:
            continue
        column = names.index(source)
        dimensions = np.exp(priors.mean[column])
        rows.append(TargetPrior(name=name, column=column,
                                diagonal=float(np.linalg.norm(dimensions)),
                                longest_extent=float(dimensions[0])))
    return rows


def pca_extents(points: np.ndarray) -> np.ndarray:
    """Principal-axis extents of a point set, longest first.

    The priors describe ``descending PCA OBB extents`` of complete meshes, so the
    host and the block have to be measured the same way; an axis-aligned box
    over-reports a rotated object by up to sqrt(3) and would widen every test.
    """
    if len(points) < 3:
        return np.zeros(3)
    centred = points - points.mean(axis=0)
    _, _, basis = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ basis.T
    return np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]


def host_candidates(xyz: np.ndarray, labels: np.ndarray, table: list[TargetPrior],
                    config: SplitConfig) -> list[tuple[int, float]]:
    """Hosts large enough to hide a target object, largest first.

    A host is suspicious when its longest extent is at least ``min_host_ratio``
    times some target class's typical longest edge: it is so much larger than the
    object that the object cannot be its own instance.  Ordering by extent spends
    the ``max_hosts`` budget on the instances that hide the most.
    """
    found: list[tuple[int, float]] = []
    for instance_id in np.unique(labels[labels >= 0]):
        members = np.flatnonzero(labels == instance_id)
        if len(members) < config.min_host_support:
            continue
        longest = float(pca_extents(xyz[members])[0])
        if any(longest / max(row.longest_extent, 1e-6) >= config.min_host_ratio for row in table):
            found.append((int(instance_id), longest))
    found.sort(key=lambda item: (-item[1], item[0]))
    return found[: config.max_hosts]


def part_class(longest: float, table: list[TargetPrior],
               window: tuple[float, float]) -> tuple[TargetPrior, float] | None:
    """Return ``(class, size_ratio)`` for a block, or ``None`` when no class fits.

    Among the classes whose window admits the block, the one whose ratio sits
    closest to 1 wins.  The ratio is against the class's typical longest edge, so a
    0.9 m block cannot pass as a cup merely because the cube diagonal is larger.
    """
    low, high = window
    best = None
    for row in table:
        ratio = float(longest / max(row.longest_extent, 1e-6))
        if not low <= ratio <= high:
            continue
        if best is None or abs(ratio - 1.0) < abs(best[1] - 1.0):
            best = (row, ratio)
    return best


def kmeans_labels(values: np.ndarray, k: int) -> np.ndarray:
    """k-means over the instance features; ``n_init``/``random_state`` keep it stable."""
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, n_init=4, random_state=0).fit(values).labels_


def split_host(xyz: np.ndarray, features: np.ndarray, host_id: int,
               host_members: np.ndarray, table: list[TargetPrior],
               config: SplitConfig) -> list[SplitPart]:
    """Cut one host into class-sized blocks with k-means over its instance features.

    Only the Gaussians within ``local_radius`` of the host centroid are clustered:
    a host can be a long surface, and a global k-means would spend its clusters
    separating the far end of the surface from the near end instead of separating
    the object from the surface it sits on.  Smaller ``k`` is tried first, so the
    coarse partitions claim their points before a finer partition can re-cut them.
    """
    centroid = xyz[host_members].mean(axis=0)
    local = host_members[np.linalg.norm(xyz[host_members] - centroid, axis=1)
                         <= config.local_radius]
    if len(local) < 2 * config.part_min_support:
        return []

    accepted: list[SplitPart] = []
    taken = np.zeros(0, dtype=np.int64)
    for k in sorted(set(config.ks)):
        if k < 2 or k > len(local):
            continue
        assignment = kmeans_labels(features[local], k)
        sizes = np.bincount(assignment, minlength=k)
        for cluster in np.argsort(-sizes, kind="stable"):
            members = local[assignment == cluster]
            if len(members) < config.part_min_support:
                continue
            if len(taken):
                members = members[~np.isin(members, taken)]
                if len(members) < config.part_min_support:
                    continue
            # k-means works in feature space, so a cluster can be a scatter of points
            # from opposite ends of the surface. Keep only its largest spatial
            # component, otherwise the "object" is a feature cluster, not a thing.
            members = largest_component(xyz[members], members, config.part_voxel)
            if len(members) < config.part_min_support:
                continue
            if components_ratio(xyz[members]) < config.part_connectivity:
                continue
            match = part_class(float(pca_extents(xyz[members])[0]), table, config.size_window)
            if match is None:
                continue
            row, ratio = match
            accepted.append(SplitPart(host=host_id, members=members, class_name=row.name,
                                      size_ratio=ratio,
                                      score=round(float(np.exp(-abs(np.log(ratio)))), 4)))
            taken = np.concatenate([taken, members])
    return accepted


def host_survives(xyz: np.ndarray, host_members: np.ndarray, parts: list[SplitPart],
                  config: SplitConfig) -> bool:
    """The rest of the host has to stay as connected as it already was.

    A carve that leaves the host in two disconnected halves rewrites the baseline
    partition instead of extracting an object from it, and a host that shrinks to
    almost nothing stops being an instance the baseline can be compared against.
    The bar is the host's *own* connectivity, because many baseline hosts are merged
    surfaces whose connectivity is already below ``remainder_connectivity``; requiring
    an absolute 0.7 rejected almost every carve (measured pass rate 2/35, 4/57, 0/78).
    """
    if not parts:
        return False
    removed = np.concatenate([part.members for part in parts])
    remainder = np.setdiff1d(host_members, removed)
    if len(remainder) < config.remainder_min_support:
        return False
    before = components_ratio(xyz[host_members])
    threshold = min(config.remainder_connectivity, max(0.0, before - 0.1))
    return components_ratio(xyz[remainder]) >= threshold


def bounding_box(points: np.ndarray) -> list[float]:
    """Axis-aligned eight-corner box, in the layout the recovery path uses."""
    low, high = points.min(axis=0), points.max(axis=0)
    corners: list[float] = []
    for corner_x in (low[0], high[0]):
        for corner_y in (low[1], high[1]):
            for corner_z in (low[2], high[2]):
                corners.extend([float(corner_x), float(corner_y), float(corner_z)])
    return corners


def run(xyz: np.ndarray, features: np.ndarray, labels: np.ndarray, instances,
        priors, config: SplitConfig) -> SplitResult:
    """Run the host-split pass over one scene.

    ``labels`` is the baseline partition and ``instances`` its metadata; neither is
    mutated.  Every baseline instance keeps its id and its Gaussians except where a
    block was carved out and the host survived, and the new ids continue after the
    largest existing id.
    """
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) != len(xyz):
        raise ValueError("baseline labels and scene points disagree")
    baseline = {int(key): dict(value) for key, value in instances.items()}
    table = target_table(priors, config.classes)
    if not table:
        raise ValueError("none of the requested classes is present in the priors")

    hosts = host_candidates(xyz, labels, table, config)
    parts: list[SplitPart] = []
    hosts_split = 0
    for host_id, _ in hosts:
        host_members = np.flatnonzero(labels == host_id)
        found = split_host(xyz, features, host_id, host_members, table, config)
        if not host_survives(xyz, host_members, found, config):
            continue        # rollback: the host keeps every Gaussian
        parts.extend(found)
        hosts_split += 1

    out_labels = labels.copy()
    out = {str(key): dict(value) for key, value in baseline.items()}
    next_id = max(baseline, default=-1) + 1
    touched: set[int] = set()
    for part in parts:
        out_labels[part.members] = next_id
        out[str(next_id)] = {"bbox": bounding_box(xyz[part.members]),
                             "class": part.class_name, "score": part.score}
        touched.add(part.host)
        next_id += 1
    # a split shrinks its host, so its box has to follow the surviving Gaussians;
    # membership and the instance set itself stay as the baseline left them
    for host_id in sorted(touched):
        remaining = np.flatnonzero(out_labels == host_id)
        if len(remaining):
            out[str(host_id)] = {"bbox": bounding_box(xyz[remaining]),
                                 "class": out[str(host_id)]["class"],
                                 "score": out[str(host_id)]["score"]}

    by_class: dict[str, int] = {}
    for part in parts:
        by_class[part.class_name] = by_class.get(part.class_name, 0) + 1
    stats = {"hosts_considered": len(hosts), "hosts_split": hosts_split,
             "parts_accepted": len(parts), "parts_by_class": dict(sorted(by_class.items())),
             "baseline_instances": len(baseline)}
    return SplitResult(labels=out_labels, instances=out, stats=stats, parts=parts)


def resolve(path: Path) -> Path:
    """Accept a path relative to the working directory or to the repository root."""
    if path.is_absolute() or path.exists():
        return path
    candidate = ROOT / path
    return candidate if candidate.exists() else path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--scene-root", type=Path, required=True,
                        help="root holding <scene>/output_models/point_cloud/iteration_30000/"
                             "scene_point_cloud.ply and <scene>/saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--baseline", type=Path, required=True,
                        help="baseline prediction with point_labels and instances, "
                             "e.g. outputs/full/a0/<scene>/output.json")
    parser.add_argument("--priors", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"),
                        help="v2 metric priors; read through load_fusion_priors")
    parser.add_argument("--classes", nargs="+", default=list(TARGET_CLASSES),
                        help="target classes; mapped to prior names through ALIAS")
    parser.add_argument("--min-host-ratio", type=float, default=2.5,
                        help="a host's longest extent must reach this multiple of some "
                             "target class's diagonal")
    parser.add_argument("--ks", nargs="+", type=int, default=[2, 3, 4, 6],
                        help="k-means cluster counts tried inside every host")
    parser.add_argument("--part-min-support", type=int, default=50)
    parser.add_argument("--part-connectivity", type=float, default=0.5,
                        help="share of a block that must sit in its largest connected component")
    parser.add_argument("--size-window", type=float, nargs=2, default=(0.5, 2.0),
                        metavar=("LOW", "HIGH"),
                        help="allowed ratio of a block's longest extent to a class diagonal")
    parser.add_argument("--max-hosts", type=int, default=200)
    parser.add_argument("--local-radius", type=float, default=1.5,
                        help="cluster only the host Gaussians within this radius of its centroid")
    parser.add_argument("--output", type=Path, required=True,
                        help="output directory; the prediction is written as output.json")
    args = parser.parse_args(argv)

    from category_priors.evaluator import load_ply_xyz
    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features

    scene_root = args.scene_root / args.scene
    xyz = load_ply_xyz(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    features = read_ply_features(scene_root / "saga/contrastive_feature_point_cloud.ply",
                                 FEATURE_PREFIX)
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    priors = load_fusion_priors(resolve(args.priors))

    baseline_payload = json.loads(args.baseline.read_text(encoding="utf-8"))
    labels = np.asarray(baseline_payload["point_labels"], dtype=np.int64)
    instances = {int(key): value for key, value in baseline_payload["instances"].items()}

    config = SplitConfig(classes=tuple(args.classes), min_host_ratio=args.min_host_ratio,
                         ks=tuple(args.ks), part_min_support=args.part_min_support,
                         part_connectivity=args.part_connectivity,
                         size_window=tuple(args.size_window), max_hosts=args.max_hosts,
                         local_radius=args.local_radius)
    result = run(xyz, features, labels, instances, priors, config)

    out = dict(baseline_payload)
    out["point_labels"] = result.labels.tolist()
    out["instances"] = result.instances
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "output.json").write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps({"scene": args.scene, **result.stats}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
