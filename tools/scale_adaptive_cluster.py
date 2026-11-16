"""Cluster with a minimum size that adapts to each candidate's 3-D extent.

The teacher baseline demands ``min_cluster_size=10`` on a 10k uniform sample.
Measured on the 48 development scenes, the 28 ground-truth instances with fewer
than 1500 Gaussians receive 1.2-22.3 sample points (median 6.3), so that absolute
threshold removes most of them before any class knowledge could help. Raising the
sample to 100k does not rescue them either: the threshold is absolute while the
sample budget is not, so the clustering either shatters or collapses.

This tool keeps the sample at 10k and changes only the acceptance rule. HDBSCAN
runs permissively (``--min-size``), and each candidate is then accepted when its
support is compatible with the support its own size implies:

    k >= alpha * k_hat(L)

``k_hat`` is fitted *inside the same scene* from the candidates that are already
obviously whole (well connected, non-tiny), so no external assumption about
density is needed. The class-conditioned arm additionally requires that ``L`` be
a plausible diagonal under the training size priors of some ScanNet200 class.

    python tools/scale_adaptive_cluster.py --saga-root ... --scene scene0019_01 \
        --mode a2 --out outputs/scale/A2/scene0019_01
"""
from __future__ import annotations

import argparse
import json
import sys
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FEATURE_PREFIX = "f_"
SEMANTIC_PREFIX = "sf_"


def read_ply_columns(path: Path, names: list[str]) -> np.ndarray:
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    return np.column_stack([np.asarray(vertex[name], dtype=np.float64) for name in names])


def read_ply_features(path: Path, prefix: str, dims: int = 32) -> np.ndarray:
    return read_ply_columns(path, [f"{prefix}{index}" for index in range(dims)])


def unit_cube(points: np.ndarray) -> np.ndarray:
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    span = np.where((maximum - minimum) > 1e-12, maximum - minimum, 1.0)
    return (points - minimum) / span


def normalize_rows(array: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norm, 1e-8)


def hybrid_distance(features: np.ndarray, xyz: np.ndarray, ratio: float) -> np.ndarray:
    similarity = features @ features.T
    feature_distance = np.clip(1.0 - similarity, 0.0, None)
    spatial = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    feature_distance = feature_distance / max(float(feature_distance.max()), 1e-8)
    spatial = spatial / max(float(spatial.max()), 1e-8)
    return ratio * feature_distance + (1.0 - ratio) * spatial


def centers_of(features: np.ndarray, xyz: np.ndarray, labels: np.ndarray):
    ids = sorted(int(value) for value in np.unique(labels) if value >= 0)
    if not ids:
        return [], np.zeros((0, features.shape[1])), np.zeros((0, xyz.shape[1]))
    feature_centers = np.stack([normalize_rows(features[labels == c].mean(0, keepdims=True))[0]
                                for c in ids])
    xyz_centers = np.stack([xyz[labels == c].mean(0) for c in ids])
    return ids, feature_centers, xyz_centers


def cluster_centers(features: np.ndarray, xyz: np.ndarray, take: int, minimum: int,
                    min_samples: int, ratio: float, rng):
    """Sample ``take`` points, cluster them, return centres, support and their own radius."""
    from hdbscan import HDBSCAN

    take = int(min(take, len(features)))
    picked = rng.choice(len(features), take, replace=False)
    distance = hybrid_distance(features[picked], xyz[picked], ratio)
    labels = HDBSCAN(min_cluster_size=minimum, min_samples=min_samples,
                     cluster_selection_epsilon=0.01, allow_single_cluster=False,
                     metric="precomputed").fit_predict(distance)
    del distance
    ids, feature_centers, xyz_centers = centers_of(features[picked], xyz[picked], labels)
    support = np.asarray([int((labels == cluster_id).sum()) for cluster_id in ids],
                         dtype=np.int64)
    # how far the cluster itself reaches (90th percentile, so a stray sample cannot inflate
    # it): the assignment uses it as the centre's influence radius
    radii = np.zeros(len(ids), dtype=np.float64)
    for position, cluster_id in enumerate(ids):
        members = xyz[picked][labels == cluster_id]
        if len(members) > 1:
            radii[position] = float(np.percentile(
                np.linalg.norm(members - xyz_centers[position], axis=1), 90))
    return ids, feature_centers, xyz_centers, support, radii


def center_distance(feature_left: np.ndarray, xyz_left: np.ndarray,
                    feature_right: np.ndarray, xyz_right: np.ndarray, ratio: float) -> float:
    """Same hybrid the clustering uses, but between two centres instead of two samples."""
    return float(ratio * (1.0 - float(feature_left @ feature_right))
                 + (1.0 - ratio) * float(np.linalg.norm(xyz_left - xyz_right)))


def merge_centers(feature_centers: np.ndarray, xyz_centers: np.ndarray, support: np.ndarray,
                  radii: np.ndarray, ratio: float, threshold: float):
    """Fold the centres that overlapping tiles produced for the same object.

    Merging is transitive (union-find over the centre graph), not greedy: a 1-2 m object
    straddles several tiles, and the chain of near-identical centres along it has to collapse
    into one, otherwise the assignment cuts the object at every tile boundary. The threshold
    is the same hybrid distance the clustering uses, so a cup sitting on a table stays apart
    from the table: the two are close in xyz but far in feature space.
    """
    if len(feature_centers) == 0:
        return feature_centers, xyz_centers, support, radii
    count = len(feature_centers)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    similarity = feature_centers @ feature_centers.T
    feature_distance = np.clip(1.0 - similarity, 0.0, None)
    spacing = np.linalg.norm(xyz_centers[:, None, :] - xyz_centers[None, :, :], axis=-1)
    upper = np.triu_indices(count, k=1)
    hybrid = ratio * feature_distance[upper] + (1.0 - ratio) * spacing[upper]
    for position in np.flatnonzero(hybrid < threshold):
        union(int(upper[0][position]), int(upper[1][position]))

    groups: dict[int, list[int]] = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    kept: list[int] = []
    merged_support: list[int] = []
    merged_radius: list[float] = []
    for members in groups.values():
        owner = int(max(members, key=lambda index: int(support[index])))
        kept.append(owner)
        merged_support.append(int(support[members].sum()))
        merged_radius.append(float(max(radii[index] for index in members)))
    kept_array = np.asarray(kept, dtype=np.int64)
    return (feature_centers[kept_array], xyz_centers[kept_array],
            np.asarray(merged_support, dtype=np.int64), np.asarray(merged_radius))


def tiled_centers(features: np.ndarray, xyz: np.ndarray, span: np.ndarray, config: dict,
                  minimum: int, min_samples: int, ratio: float, rng):
    """Cluster inside metric tiles so a small object is sampled densely enough to form.

    The baseline draws a single sample for the whole scene: at 10k points over 1.37M
    Gaussians a 500-Gaussian object receives about four, and ``min_cluster_size=10`` then
    guarantees it can never be a cluster. Sampling per tile raises the local rate by an
    order of magnitude while keeping HDBSCAN's precomputed distance small. A halo makes an
    object near a boundary whole on both sides; ``merge_centers`` then folds the duplicate
    centres back together.
    """
    step = np.maximum(config["tile_size"] / np.maximum(span, 1e-6), 1e-9)
    halo = np.maximum(config["halo"] / np.maximum(span, 1e-6), 0.0)
    cells = np.floor(xyz / step).astype(np.int64)
    collected = []
    for cell in np.unique(cells, axis=0):
        low = cell * step - halo
        high = (cell + 1) * step + halo
        inside = np.flatnonzero(np.all((xyz >= low) & (xyz <= high), axis=1))
        if len(inside) < max(minimum * 3, 200):
            continue
        _, feature_centers, xyz_centers, support, radii = cluster_centers(
            features[inside], xyz[inside], config["tile_sample"], minimum, min_samples,
            ratio, rng)
        if len(feature_centers):
            collected.append((feature_centers, xyz_centers, support, radii))
    if not collected:
        empty = np.zeros((0, features.shape[1]))
        return ([], empty, np.zeros((0, xyz.shape[1])), np.zeros(0, dtype=np.int64),
                np.zeros(0))
    feature_centers = np.concatenate([item[0] for item in collected])
    xyz_centers = np.concatenate([item[1] for item in collected])
    support = np.concatenate([item[2] for item in collected])
    radii = np.concatenate([item[3] for item in collected])
    feature_centers, xyz_centers, support, radii = merge_centers(
        feature_centers, xyz_centers, support, radii, ratio, config["center_merge"])
    return (list(range(len(feature_centers))), feature_centers, xyz_centers, support, radii)


def merge_instances(rows: list[dict], member_sets: dict, features: np.ndarray,
                    xyz: np.ndarray, distance: float, similarity: float,
                    plausibility=None) -> list[dict]:
    """Merge instances that are two pieces of the same object.

    Tiled clustering raises recall by letting small regions form, but it also cuts a chair
    into its seat and its back. Measured on 939 predictions: the unmatched ones are not
    walls or noise -- 59% of their Gaussians sit inside a real GT instance, they are compact
    (connectivity 0.96) and object-sized (0.8 m). So the precision loss is fragmentation,
    and the fix is to glue the pieces back, not to filter them out.
    """
    count = len(rows)
    if count < 2:
        return rows
    centres = np.stack([features[member_sets[id(row)]].mean(axis=0) for row in rows])
    centres = centres / np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-8)
    radii = np.asarray([float(np.percentile(
        np.linalg.norm(xyz[member_sets[id(row)]] - xyz[member_sets[id(row)]].mean(axis=0), axis=1), 90))
        for row in rows])
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    centre_distance = np.linalg.norm(
        np.stack([xyz[member_sets[id(row)]].mean(axis=0) for row in rows])[:, None, :]
        - np.stack([xyz[member_sets[id(row)]].mean(axis=0) for row in rows])[None, :, :], axis=-1)
    touch = centre_distance - radii[:, None] - radii[None, :] <= distance
    close = (centres @ centres.T) >= similarity
    for left, right in zip(*np.where(np.triu(touch & close, k=1))):
        if plausibility is not None:
            # a fragment pair is only one object if joining them looks *more* like a real
            # object than either piece did on its own
            union_ids = np.union1d(member_sets[id(rows[int(left)])], member_sets[id(rows[int(right)])])
            points = xyz[union_ids]
            merged_extent = float(np.linalg.norm(points.max(0) - points.min(0)))
            before = max(plausibility(float(rows[int(left)]["extent"])),
                         plausibility(float(rows[int(right)]["extent"])))
            if plausibility(merged_extent) < before:
                continue
        union(int(left), int(right))

    groups: dict[int, list[int]] = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    if len(groups) == count:
        return rows
    merged: list[dict] = []
    for members in groups.values():
        union_ids = set()
        for index in members:
            union_ids.update(member_sets[id(rows[index])].tolist())
        ids = np.asarray(sorted(union_ids), dtype=np.int64)
        points = xyz[ids]
        low, high = points.min(axis=0), points.max(axis=0)
        merged.append({"members": len(ids), "extent": round(float(np.linalg.norm(high - low)), 4),
                       "connectivity": round(connectivity_ratio(points), 3),
                       "boxes": [low.tolist(), high.tolist()],
                       "merged_from": [rows[index]["members"] for index in members]})
        member_sets[id(merged[-1])] = ids
    merged.sort(key=lambda row: row["members"], reverse=True)
    return merged


def assign(features: np.ndarray, xyz: np.ndarray, feature_centers: np.ndarray,
           xyz_centers: np.ndarray, ratio: float, threshold: float,
           chunk: int = 200_000, radii: np.ndarray | None = None,
           radius_scale: float = 0.0, radius_floor: float = 0.0) -> np.ndarray:
    """Replicate postprocess._assign_to_centers without torch.

    With ``radii`` the spatial term becomes *relative*: distance is divided by the centre's
    own radius, so a cup competes with the table it stands on in units of "how far outside my
    own size am I", not in metres. That is what lets a small centre win its own footprint
    instead of losing every point to the large neighbour. ``radius_floor`` keeps a handful of
    points from defining an absurdly small radius.
    """
    if len(feature_centers) == 0:
        return np.full(len(features), -1, dtype=np.int64)
    labels = np.empty(len(features), dtype=np.int64)
    scaled = None
    if radii is not None:
        scaled = np.maximum(radii, radius_floor) if radius_floor > 0 else radii
        scaled = np.maximum(scaled, 1e-6)
    for start in range(0, len(features), chunk):
        stop = min(start + chunk, len(features))
        feature_similarity = np.clip(features[start:stop] @ feature_centers.T, -1.0, 1.0)
        spatial_distance = np.linalg.norm(
            xyz[start:stop, None, :] - xyz_centers[None, :, :], axis=-1)
        if scaled is None:
            spatial = np.exp(-spatial_distance)
        else:
            spatial = np.exp(-spatial_distance / scaled[None, :])
        hybrid = ratio * feature_similarity + (1.0 - ratio) * np.clip(spatial, 0.0, 1.0)
        if scaled is not None and radius_scale > 0:
            outside = (spatial_distance / scaled[None, :]) > radius_scale
            hybrid = np.where(outside, -1e9, hybrid)
        logits = hybrid * 10.0
        logits -= logits.max(axis=1, keepdims=True)
        confidence = np.exp(logits)
        confidence /= confidence.sum(axis=1, keepdims=True)
        best = confidence.max(axis=1)
        choice = confidence.argmax(axis=1)
        out = np.where(best < threshold, -1, choice)
        labels[start:stop] = out
    return labels


def connectivity_ratio(xyz: np.ndarray, voxel: float = 0.02) -> float:
    """Largest 6-connected component's share of the members."""
    if len(xyz) == 0:
        return 0.0
    cells = np.floor(xyz / voxel).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    index = {tuple(cell): position for position, cell in enumerate(unique)}
    parent = list(range(len(unique)))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    for position, cell in enumerate(unique):
        for axis in range(3):
            neighbour = list(cell)
            neighbour[axis] += 1
            other = index.get(tuple(neighbour))
            if other is not None:
                union(position, other)
    roots = np.array([find(value) for value in inverse])
    counts = np.bincount(roots)
    return float(counts.max() / max(len(inverse), 1))


def fit_k_hat(sizes: np.ndarray, supports: np.ndarray) -> tuple[float, float]:
    """Robust power law ``k ~ exp(a) * L**b`` over well-formed candidates."""
    mask = (supports >= 8) & (sizes > 0.02)
    if mask.sum() < 5:
        return math.log(10.0), 0.0
    x = np.log(sizes[mask])
    y = np.log(supports[mask])
    design = np.column_stack([np.ones_like(x), x])
    weights = np.ones_like(x)
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    for _ in range(8):  # IRLS with Huber weights, so a few huge blobs cannot dominate
        residual = y - design @ coefficients
        scale = max(np.median(np.abs(residual)) * 1.4826, 1e-3)
        weights = np.minimum(1.0, 1.345 * scale / np.maximum(np.abs(residual), 1e-6))
        weighted = design * weights[:, None]
        coefficients = np.linalg.lstsq(weighted.T @ design, weighted.T @ y, rcond=None)[0]
    return float(coefficients[0]), float(coefficients[1])


def prior_table(priors_path: Path):
    """Load the size prior once and return ``extent -> max class plausibility``.

    ``size_plausibility`` re-reads the JSON on every call, which is fine for a handful of
    candidates but not for filtering every instance in a scene. The returned callable gives
    the best plausibility over all measured classes, which is what "could this be *some*
    object" means.
    """
    payload = json.loads(Path(priors_path).read_text(encoding="utf-8"))
    means = np.asarray(payload["log_dimensions_mean"], dtype=np.float64)
    stds = np.asarray(payload["log_dimensions_std"], dtype=np.float64)
    counts = np.asarray(payload.get("counts", np.ones(len(means))), dtype=np.float64)
    valid = np.asarray(payload.get("valid", np.ones(len(means), dtype=bool)), dtype=bool)
    keep = valid & np.isfinite(means).all(axis=1) & (counts > 0)
    means, stds, counts = means[keep], np.maximum(stds[keep], 1e-6), counts[keep]
    weights = counts / max(float(counts.sum()), 1.0)

    def best(extent: float) -> float:
        if not len(means) or extent <= 0:
            return 0.0
        log_extent = np.log(max(extent, 1e-6))
        # extent against the class's diagonal: compare like with like
        diagonal = np.linalg.norm(np.exp(means), axis=1)
        z = (np.log(max(extent, 1e-6)) - np.log(np.maximum(diagonal, 1e-6))) / np.maximum(
            stds.mean(axis=1), 1e-6)
        density = np.exp(-0.5 * z * z)
        return float(np.max(density))

    return best


def size_plausibility(priors_path: Path, extent: float, class_name: str | None = None) -> float:
    """Density of ``extent`` under the size prior of one class, or the mixture.

    The first version of this函数 ignored ``class_name`` entirely: it always
    returned the class-frequency-weighted mixture, so the "class-conditioned" arm
    never actually used the candidate's class. That is fixed here -- passing a
    class name evaluates that class's own size distribution.

    An independent audit also caught the density being scaled by the number of
    Monte-Carlo samples per class; each class now contributes a normalised kernel.
    """
    payload = json.loads(priors_path.read_text(encoding="utf-8"))
    means = np.asarray(payload["log_dimensions_mean"], dtype=np.float64)
    stds = np.asarray(payload["log_dimensions_std"], dtype=np.float64)
    counts = np.asarray(payload.get("counts", np.ones(len(means))), dtype=np.float64)
    valid = np.asarray(payload.get("valid", np.ones(len(means), dtype=bool)), dtype=bool)
    names = [str(name).lower() for name in payload.get("class_names", [])]
    keep = valid & np.isfinite(means).all(axis=1) & (counts > 0)

    if class_name is not None and names:
        target = str(class_name).lower()
        matches = [index for index, name in enumerate(names) if name == target and keep[index]]
        if matches:
            keep = np.zeros_like(keep)
            keep[matches[0]] = True

    means, stds, counts = means[keep], stds[keep], counts[keep]
    if not len(means):
        return 0.0
    rng = np.random.default_rng(0)
    samples_per_class = 256
    samples = rng.normal(means[:, None, :], np.maximum(stds[:, None, :], 1e-3),
                         size=(len(means), samples_per_class, 3))
    log_diagonals = np.log(np.maximum(np.linalg.norm(np.exp(samples), axis=-1), 1e-6))
    weights = counts / counts.sum()
    bandwidth = 0.25
    kernel = np.exp(-0.5 * ((math.log(max(extent, 1e-6)) - log_diagonals) / bandwidth) ** 2)
    # per-class mean kernel, then the weighted mixture: no sample-count inflation
    per_class = kernel.mean(axis=1) / (bandwidth * math.sqrt(2 * math.pi))
    return float((weights * per_class).sum())


CLASSES = (
    "chair", "table", "plant", "flower", "foliage", "tv", "painting",
    "sofa", "cabinet", "bed", "wall", "floor", "ceiling", "person",
    "socket", "remote", "key", "book", "lighting", "switch", "door",
    "window", "lamp", "speaker", "computer", "fan", "refrigerator",
    "robot", "cup", "vase", "phone", "trash can",
)


def assign_classes(semantic: np.ndarray, label_features: np.ndarray,
                   members: np.ndarray, *, xyz: np.ndarray | None = None,
                   fusion: object | None = None) -> tuple[str, float]:
    """Pick the class of an instance.

    ``semantic`` mode keeps the historical behaviour (cosine to the text table).
    When a ``fusion`` prior is supplied the class comes from the calibrated
    posterior over geometry, semantics and training frequency, which reaches 65%
    top-1 against 44% for semantics alone on the same 467 instances.
    """
    if not len(members) or label_features is None:
        return "object", 0.0
    prototype = normalize_rows(semantic[members].mean(0, keepdims=True))[0]
    if fusion is not None and xyz is not None:
        from category_priors.class_posterior import class_posterior
        points = xyz[members]
        centred = points - points.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        projected = centred @ vt.T
        dims = projected.max(axis=0) - projected.min(axis=0)
        name, scores = class_posterior(dims, prototype, label_features, fusion,
                                       truncation=False)
        # the evaluator requires a score in [0, 1]; the posterior scores are unbounded
        # log-likelihoods, so report the softmax probability of the chosen class
        shifted = np.exp(scores - scores.max())
        confidence = float(shifted[int(np.argmax(scores))] / max(shifted.sum(), 1e-12))
        return name, confidence
    similarity = normalize_rows(label_features) @ prototype
    best = int(similarity.argmax())
    return CLASSES[best], float(similarity[best])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--priors", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs/baseline/metric-priors-train.json")
    parser.add_argument("--mode", choices=("a0", "a1", "a2", "a3"), required=True)
    parser.add_argument("--sample-num", type=int, default=10000)
    parser.add_argument("--feature-ratio", type=float, default=0.5)
    parser.add_argument("--instance-threshold", type=float, default=0.3)
    parser.add_argument("--min-size", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min-samples", type=int, default=None,
                        help="HDBSCAN min_samples; default follows --min-size. Fix it to isolate min_cluster_size")
    parser.add_argument("--connectivity", type=float, default=0.0,
                        help="reject clusters whose largest connected component is smaller (0 disables)")
    parser.add_argument("--plausibility", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--class-mode", choices=("semantic", "fused"), default="semantic",
                        help="fused uses the calibrated geometry+semantic+frequency posterior")
    parser.add_argument("--class-priors", type=Path, default=None,
                        help="v2 metric priors required by --class-mode fused")
    parser.add_argument("--label-features", type=Path, default=None,
                        help="npy copy of the 32x32 class text table (convert once from label_features.pt)")
    parser.add_argument("--split", action="store_true", help="carve compact, feature-distinct sub-objects out of large instances")
    parser.add_argument("--split-min-members", type=int, default=5000)
    parser.add_argument("--split-min-size", type=int, default=20)
    parser.add_argument("--split-feature-distance", type=float, default=0.15)
    parser.add_argument("--split-sample", type=int, default=20000)
    parser.add_argument("--split-max-per-host", type=int, default=2)
    parser.add_argument("--split-host-extent", type=float, default=1.5)
    parser.add_argument("--split-max-extent", type=float, default=1.0)
    parser.add_argument("--two-pass", action="store_true", help="baseline clustering stays as the backbone; a second small-scale pass runs on the leftover points")
    parser.add_argument("--max-clusters", type=int, default=0,
                        help="keep only the largest N accepted clusters (0 = no limit)")
    parser.add_argument("--tile-size", type=float, default=0.0,
                        help="cluster inside metric tiles of this side (metres); 0 = the "
                             "original whole-scene 10k sample")
    parser.add_argument("--tile-halo", type=float, default=0.6,
                        help="metres each tile is grown by, so a boundary object appears whole")
    parser.add_argument("--tile-sample", type=int, default=2000,
                        help="points sampled per tile (each tile gets its own HDBSCAN)")
    parser.add_argument("--center-merge", type=float, default=0.08,
                        help="hybrid distance below which two tiles' centres are the same object")
    parser.add_argument("--assign-floor", type=float, default=0.0,
                        help="minimum influence radius in metres, so a tiny cluster still owns its footprint")
    parser.add_argument("--merge-adjacent", action="store_true",
                        help="glue back pieces of one object that tiled clustering cut apart")
    parser.add_argument("--merge-distance", type=float, default=0.05,
                        help="metres two instances may be apart and still count as adjacent")
    parser.add_argument("--merge-plausible", action="store_true",
                        help="only merge when the union looks at least as plausible under the size prior")
    parser.add_argument("--prior-floor", type=float, default=0.0,
                        help="drop instances whose extent is implausible for every class")
    parser.add_argument("--merge-similarity", type=float, default=0.85,
                        help="cosine similarity of the two instances' feature centres")
    parser.add_argument("--assign-radius", type=float, default=0.0,
                        help="cap each centre's reach at this multiple of its cluster's own "
                             "radius (0 = off, the original soft assignment)")
    parser.add_argument("--centers-out", type=Path, default=None,
                        help="optional npz with tile centres/support in normalized and world "
                             "coordinates, for host-ownership diagnostics")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from hdbscan import HDBSCAN

    root = args.saga_root / args.scene
    xyz = read_ply_columns(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply",
                           ["x", "y", "z"])
    features = read_ply_features(root / "saga/contrastive_feature_point_cloud.ply", FEATURE_PREFIX)
    semantic = read_ply_features(root / "saga/contrastive_feature_point_cloud.ply", SEMANTIC_PREFIX)
    label_features = np.load(args.label_features) if args.label_features else None
    fusion = None
    if args.class_mode == "fused":
        if args.class_priors is None or label_features is None:
            raise SystemExit("--class-mode fused needs --class-priors and --label-features")
        from category_priors.class_posterior import load_fusion_priors
        fusion = load_fusion_priors(args.class_priors)
    point_count = len(xyz)
    normalized_features = normalize_rows(features)
    normalized_xyz = unit_cube(xyz)

    rng = np.random.default_rng(args.seed)

    minimum = 10 if (args.mode == "a0" or args.two_pass) else int(args.min_size)
    min_samples = minimum if args.min_samples is None else int(args.min_samples)

    tiling = None
    if args.tile_size > 0:
        span = xyz.max(axis=0) - xyz.min(axis=0)
        ids, feature_centers, xyz_centers, tile_support, tile_radii = tiled_centers(
            normalized_features, normalized_xyz, span,
            {"tile_size": args.tile_size, "halo": args.tile_halo,
             "tile_sample": args.tile_sample, "center_merge": args.center_merge},
            minimum, min_samples, args.feature_ratio, rng)
        if args.centers_out is not None:
            args.centers_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.centers_out,
                     xyz_centers=np.asarray(xyz_centers, dtype=np.float64),
                     support=np.asarray(tile_support, dtype=np.int64),
                     radii=np.asarray(tile_radii, dtype=np.float64),
                     span=np.asarray(span, dtype=np.float64),
                     origin=np.asarray(xyz.min(axis=0), dtype=np.float64),
                     feature_centers=np.asarray(feature_centers, dtype=np.float64))
        sampled_labels = None
        support_override = tile_support
        # more centres than the baseline, so the assignment is chunked to keep the
        # per-chunk similarity matrix bounded instead of dropping centres
        chunk = max(5_000, min(200_000, int(6e7 / max(len(feature_centers), 1))))
        assigned = assign(normalized_features, normalized_xyz, feature_centers, xyz_centers,
                          args.feature_ratio, args.instance_threshold, chunk=chunk,
                          radii=tile_radii, radius_scale=args.assign_radius,
                          radius_floor=(args.assign_floor / max(float(span.max()), 1e-6)
                                        if args.assign_floor > 0 else 0.0))
        tiling = {"tile_size": args.tile_size, "halo": args.tile_halo,
                  "tile_sample": args.tile_sample, "center_merge": args.center_merge,
                  "assign_radius": args.assign_radius, "assign_floor": args.assign_floor,
                  "centres": int(len(feature_centers)), "chunk": int(chunk)}
    else:
        picked = rng.choice(point_count, int(args.sample_num), replace=False)
        sampled_features = normalized_features[picked]
        sampled_xyz = normalized_xyz[picked]
        distance = hybrid_distance(sampled_features, sampled_xyz, args.feature_ratio)
        labels = HDBSCAN(min_cluster_size=minimum, min_samples=min_samples,
                         cluster_selection_epsilon=0.01, allow_single_cluster=False,
                         metric="precomputed").fit_predict(distance)
        del distance
        ids, feature_centers, xyz_centers = centers_of(sampled_features, sampled_xyz, labels)
        sampled_labels = labels
        support_override = None
        assigned = assign(normalized_features, normalized_xyz, feature_centers, xyz_centers,
                          args.feature_ratio, args.instance_threshold)

    report, keeps, member_sets = [], [], {}

    def collect(assigned_map: np.ndarray, cluster_ids, sampled_labels, stage: int,
                support_override=None) -> None:
        for center_index, cluster_id in enumerate(cluster_ids):
            members = np.flatnonzero(assigned_map == center_index)
            count = int(len(members))
            if count == 0:
                continue
            points = xyz[members]
            low = points.min(axis=0)
            high = points.max(axis=0)
            extent = float(np.linalg.norm(high - low))
            if support_override is None:
                support = int((sampled_labels == cluster_id).sum())
            else:
                support = int(support_override[center_index])
            row = {"center": center_index, "cluster": int(cluster_id), "stage": stage,
                   "support": support, "members": count, "extent": round(extent, 4),
                   "connectivity": round(connectivity_ratio(points), 3),
                   "boxes": [low.tolist(), high.tolist()]}
            member_sets[id(row)] = members
            report.append(row)

    collect(assigned, ids, sampled_labels, 1, support_override=support_override)

    stage2_note = None
    if args.two_pass:
        free = np.flatnonzero(assigned < 0)
        if len(free) >= max(500, args.min_size * 20):
            free_features = normalized_features[free]
            free_xyz = normalized_xyz[free]
            take = min(int(args.sample_num), len(free))
            local_pick = rng.choice(len(free), take, replace=False)
            second_distance = hybrid_distance(free_features[local_pick], free_xyz[local_pick],
                                              args.feature_ratio)
            second_labels = HDBSCAN(min_cluster_size=int(args.min_size),
                                    min_samples=int(args.min_size),
                                    cluster_selection_epsilon=0.01,
                                    allow_single_cluster=False,
                                    metric="precomputed").fit_predict(second_distance)
            del second_distance
            ids2, fc2, xc2 = centers_of(free_features[local_pick], free_xyz[local_pick],
                                        second_labels)
            local_assignment = assign(free_features, free_xyz, fc2, xc2,
                                      args.feature_ratio, args.instance_threshold)
            assigned2 = np.full(point_count, -1, dtype=np.int64)
            assigned2[free] = local_assignment
            collect(assigned2, ids2, second_labels, 2)
            stage2_note = {"free_points": int(len(free)), "clusters": len(ids2)}
        else:
            stage2_note = {"free_points": int(len(free)), "clusters": 0}

    if report:
        sizes = np.array([row["extent"] for row in report])
        supports = np.array([row["support"] for row in report])
        intercept, slope = fit_k_hat(sizes, supports)
    else:
        intercept, slope = math.log(10.0), 0.0
    predicted = np.exp(intercept) * np.power(np.maximum(np.array([row["extent"] for row in report]), 1e-3), slope) \
        if report else np.zeros(0)

    normalized_semantic = normalize_rows(semantic)
    for row, expected in zip(report, predicted):
        accepted = True
        reason = []
        # In the two-pass design the first stage stays exactly as the baseline
        # produced it; only the second stage is judged.
        judged = (args.mode != "a0") and (not args.two_pass or row["stage"] == 2)
        # Connectivity is a separate factor: the earlier A0/A1 comparison silently
        # enabled it for A1 only, so it could not isolate min_cluster_size.
        if args.connectivity > 0.0 and row["connectivity"] < args.connectivity:
            accepted = False
            reason.append("fragmented")
        if judged and args.mode in ("a2", "a3") and row["support"] < args.alpha * expected:
            accepted = False
            reason.append("undersupported")
        if judged and args.mode in ("a2", "a3"):
            members = member_sets[id(row)]
            class_name, confidence = assign_classes(normalized_semantic, label_features, members,
                                                     xyz=xyz, fusion=fusion)
            row["class"] = class_name
            row["class_score"] = round(confidence, 3)
            # A2: unconditional size mixture.  A3: the candidate's own class prior.
            use_class = class_name if args.mode == "a3" else None
            plausibility = size_plausibility(args.priors, row["extent"], use_class)
            row["plausibility"] = round(plausibility, 6)
            if plausibility < args.plausibility:
                accepted = False
                reason.append("implausible_size")
        row["expected"] = round(float(expected), 2)
        row["accepted"] = accepted
        row["reason"] = ",".join(reason)
        if accepted:
            keeps.append(row)

    keeps.sort(key=lambda row: row["members"], reverse=True)
    if args.max_clusters:
        keeps = keeps[: args.max_clusters]
    if args.prior_floor > 0:
        judge = prior_table(args.priors)
        kept = [row for row in keeps if judge(float(row["extent"])) >= args.prior_floor]
        dropped = len(keeps) - len(kept)
        keeps = kept
        print(f"{args.scene}: 先验接受保留 {len(keeps)}，淘汰 {dropped}", flush=True)
    if args.merge_adjacent:
        keeps = merge_instances(keeps, member_sets, normalized_features, xyz,
                                args.merge_distance, args.merge_similarity,
                                plausibility=prior_table(args.priors) if args.merge_plausible else None)

    splits = []
    if args.split:
        # Tail objects are usually not missing: they sit inside a much larger
        # instance (host size median 15,690 Gaussians against 813 for the tail).
        # Re-cluster each big host and carve out sub-regions that look like an
        # object of their own: compact, feature-distinct from the host's core and
        # of a plausible size under the class priors.
        #
        # The permissive version of this produced thousands of splits per scene:
        # the interior of a large surface is feature-heterogeneous enough that any
        # sub-clustering finds hundreds of "distinct" patches. So the search is
        # capped: only hosts much larger than a typical object, and at most a few
        # candidates per host, ranked by how much they stand out.
        normalized_semantic = normalize_rows(semantic)
        for row in keeps:
            members = member_sets[id(row)]
            if len(members) < args.split_min_members:
                continue
            host_extent = float(row["extent"])
            if host_extent < args.split_host_extent:
                continue
            sub_features = normalized_features[members]
            sub_xyz = normalized_xyz[members]
            take = min(len(members), int(args.split_sample))
            local = rng.choice(len(members), take, replace=False)
            sub_distance = hybrid_distance(sub_features[local], sub_xyz[local], args.feature_ratio)
            sub_labels = HDBSCAN(min_cluster_size=int(args.split_min_size),
                                 min_samples=int(args.split_min_size),
                                 cluster_selection_epsilon=0.01,
                                 allow_single_cluster=False,
                                 metric="precomputed").fit_predict(sub_distance)
            del sub_distance
            host_core = normalize_rows(sub_features.mean(0, keepdims=True))[0]
            candidates = []
            for cluster_id in sorted(int(v) for v in np.unique(sub_labels) if v >= 0):
                picked = local[sub_labels == cluster_id]
                if len(picked) < args.split_min_size:
                    continue
                part = members[picked]
                points = xyz[part]
                low = points.min(axis=0)
                high = points.max(axis=0)
                extent = float(np.linalg.norm(high - low))
                if extent > args.split_max_extent:
                    continue
                if connectivity_ratio(points) < args.connectivity:
                    continue
                center = normalize_rows(normalized_features[part].mean(0, keepdims=True))[0]
                distance_from_host = float(1.0 - center @ host_core)
                if distance_from_host < args.split_feature_distance:
                    continue
                if size_plausibility(args.priors, extent) < args.plausibility:
                    continue
                candidates.append({"host": row, "members": part, "extent": round(extent, 4),
                                   "feature_distance": round(distance_from_host, 4),
                                   "score": round(distance_from_host * min(1.0, 0.3 / max(extent, 0.01)), 4),
                                   "boxes": [low.tolist(), high.tolist()]})
            candidates.sort(key=lambda entry: entry["score"], reverse=True)
            splits.extend(candidates[: int(args.split_max_per_host)])
        for entry in splits:
            host_members = member_sets[id(entry["host"])]
            member_sets[id(entry["host"])] = np.setdiff1d(host_members, entry["members"])

    payload = json.loads((root / "output.json").read_text(encoding="utf-8")) \
        if (root / "output.json").is_file() else {}
    point_labels = np.full(point_count, -1, dtype=np.int64)
    instances = {}
    normalized_semantic = normalize_rows(semantic)

    def write_instance(new_id: int, members: np.ndarray, boxes) -> None:
        point_labels[members] = new_id
        low, high = boxes
        corners = []
        for corner_x in (low[0], high[0]):
            for corner_y in (low[1], high[1]):
                for corner_z in (low[2], high[2]):
                    corners.extend([corner_x, corner_y, corner_z])
        class_name, confidence = assign_classes(normalized_semantic, label_features, members,
                                                 xyz=xyz, fusion=fusion)
        instances[str(new_id)] = {"bbox": corners, "class": class_name,
                                  "score": round(max(confidence, 0.0), 4)}

    next_id = 0
    for row in keeps:
        members = member_sets[id(row)]
        if len(members) == 0:
            continue
        write_instance(next_id, members, row["boxes"])
        next_id += 1
    for entry in splits:
        write_instance(next_id, entry["members"], entry["boxes"])
        next_id += 1
    payload["point_labels"] = point_labels.tolist()
    payload["instances"] = instances
    if tiling is not None:
        payload["tiling"] = tiling
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "output.json").write_text(json.dumps(payload), encoding="utf-8")
    summary = {"scene": args.scene, "mode": args.mode, "two_pass": bool(args.two_pass),
               "gaussians": int(point_count), "clusters": len(report),
               "accepted": len(keeps), "second_stage": stage2_note, "splits": len(splits),
               "tiling": tiling,
               "k_hat": {"intercept": round(intercept, 4), "slope": round(slope, 4)},
               "rows": report}
    (args.out / "clusters.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(json.dumps({"scene": args.scene, "mode": args.mode, "two_pass": bool(args.two_pass),
                      "clusters": len(report), "accepted": len(keeps),
                      "stage2": stage2_note, "splits": len(splits),
                      "support_median": float(np.median([row["support"] for row in report])) if report else 0.0},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
