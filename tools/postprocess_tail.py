"""Size-conditioned instance formation, layered on the teacher's pipeline unchanged.

The teacher's ``postprocess.py`` already contains a small-object branch
(``cluster_other_classes``), but it covers eight hand-picked classes with one
global similarity threshold and one global minimum cluster size. This wrapper
keeps ``postprocess.py`` byte-identical and replaces just that branch at run time:

* every SAGA20 class is considered;
* the similarity cut is either the teacher's 0.7 (``uniform`` control) or that
  class's own upper quantile inside this scene (``size`` arm);
* the minimum cluster size comes from the class's metric volume times the scene's
  Gaussian density, i.e. "how many sampled points should this object contribute".

It also protects the branch's instances from the two later stages that would
otherwise delete them before anyone can see them: the k=256 majority vote walks a
handful of branch points into the background, and the ``<10`` filter drops them
outright.

    python tools/postprocess_tail.py --tail-branch size ...
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from category_priors.candidate_bank import SAGA20_CLASSES  # noqa: E402
from class_priors_for_branch import (  # noqa: E402
    class_min_cluster_size, class_threshold, expected_gaussians,
    expected_sample_count, load_class_priors, scene_density,
)

BRANCH_IDS: tuple[int, ...] = ()
BRANCH_LABELS = None
BRANCH_CLASSES: dict[int, str] = {}


def _pop_flag(argv: list[str], name: str, default=None):
    """Remove ``--name value`` (or the bare flag) from argv and return the value."""
    for index, token in enumerate(argv):
        if token == name:
            if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                value = argv[index + 1]
                del argv[index:index + 2]
                return value
            del argv[index]
            return True
    return default


def main() -> int:
    global BRANCH_IDS
    argv = list(sys.argv[1:])
    mode = _pop_flag(argv, "--tail-branch", "off")
    quantile = float(_pop_flag(argv, "--tail-similarity-quantile", 0.995))
    low = int(_pop_flag(argv, "--tail-cluster-low", 3))
    high = int(_pop_flag(argv, "--tail-cluster-high", 10))
    scale = float(_pop_flag(argv, "--tail-cluster-scale", 0.5))
    fixed_threshold = float(_pop_flag(argv, "--tail-similarity", 0.7))
    fixed_min = int(_pop_flag(argv, "--tail-min-cluster", 5))
    priors_path = _pop_flag(argv, "--tail-priors",
                            str(ROOT / "configs/baseline/metric-priors-train.json"))
    exempt = _pop_flag(argv, "--tail-protect-branch", None)
    if mode == "off":
        sys.argv = [sys.argv[0]] + argv
        import postprocess
        return postprocess.main()

    import postprocess as pp
    from category_priors.legacy_candidate_replay import LegacyKNNFilterResult

    priors = load_class_priors(Path(priors_path), ROOT / "category_priors/default_taxonomy.json")
    protect = (mode in ("uniform", "size")) if exempt is None else bool(exempt)
    original_branch = pp.cluster_other_classes
    original_knn = pp.legacy_knn_filter
    original_filter = pp.legacy_filter_small_clusters

    def branch(point_features, point_semantic_features, point_xyz, label_features,
               class_to_idx, other_classes, args):
        global BRANCH_IDS
        from hdbscan import HDBSCAN

        point_count = int(point_features.shape[0])
        output = torch.full((point_count,), -1, dtype=torch.long)
        instance_to_class: dict[int, str] = {}
        next_id = 0
        normalized_xyz = pp._unit_cube_tensor(point_xyz)
        coordinates = point_xyz.detach().cpu().numpy()
        density = scene_density(len(coordinates), coordinates.min(0), coordinates.max(0))
        sample_count = int(args.other_classes_sample_num)

        for class_name in SAGA20_CLASSES:
            if class_name not in class_to_idx:
                continue
            class_index = int(class_to_idx[class_name])
            similarity = torch.einsum(
                "nc,mc->nm", point_semantic_features, label_features[class_index:class_index + 1]
            ).squeeze(-1)
            if mode == "uniform":
                threshold = float(fixed_threshold)
                minimum = int(fixed_min)
            else:
                threshold = class_threshold(similarity.detach().cpu().numpy(), quantile)
                prior = priors.get(class_name)
                if prior is None:
                    continue
                expected = expected_gaussians(prior, density)
                selected_for_scale = int((similarity >= threshold).sum())
                samples = expected_sample_count(expected, selected_for_scale, sample_count)
                minimum = class_min_cluster_size(samples, low, high, scale)
            selected_mask = similarity >= threshold
            selected_count = int(selected_mask.sum())
            if selected_count < int(minimum):
                continue
            selected_features = point_features[selected_mask]
            selected_xyz = normalized_xyz[selected_mask]
            selected_similarity = similarity[selected_mask]
            take = min(selected_count, sample_count)
            pick = torch.randperm(selected_count)[:take]
            feature_distance = torch.clamp(
                1 - torch.einsum("ac,bc->ab", selected_features[pick], selected_features[pick]), 0)
            spatial_distance = torch.clamp(
                torch.norm(selected_xyz[pick][:, None, :] - selected_xyz[pick][None, :, :], dim=-1), 0)
            semantic_distance = torch.clamp(
                1 - torch.outer(selected_similarity[pick], selected_similarity[pick]), 0, 1)
            if float(feature_distance.max()) > 0:
                feature_distance = feature_distance / (feature_distance.max() + 1e-8)
            if float(spatial_distance.max()) > 0:
                spatial_distance = spatial_distance / (spatial_distance.max() + 1e-8)
            hybrid = (float(args.other_classes_feature_ratio) * feature_distance
                      + float(args.other_classes_spatial_ratio) * spatial_distance
                      + float(args.other_classes_semantic_ratio) * semantic_distance)
            labels = HDBSCAN(
                min_cluster_size=int(minimum), min_samples=int(minimum),
                cluster_selection_epsilon=0.01, allow_single_cluster=False,
                metric="precomputed",
            ).fit_predict(hybrid.numpy().astype(np.float64))
            # HDBSCAN ran on the sampled subset, so the centres must be built from
            # that same subset; the full selected set is only used for assignment.
            cluster_ids, feature_centers, xyz_centers = pp._cluster_centers(
                selected_features[pick], selected_xyz[pick], labels)
            print(f"[tail:{mode}] {class_name}: tau={threshold:.3f} min={minimum} "
                  f"selected={selected_count} clusters={len(cluster_ids)}")
            if not cluster_ids:
                continue
            _, center_labels = pp._assign_to_centers(
                selected_features, selected_xyz, feature_centers, xyz_centers,
                float(args.other_classes_feature_ratio), float(args.instance_threshold))
            selected_indices = torch.where(selected_mask)[0]
            for center_index in range(len(cluster_ids)):
                local = center_labels == center_index
                if int(local.sum()) < int(minimum):
                    continue
                output[selected_indices[local]] = next_id
                instance_to_class[next_id] = class_name
                next_id += 1
        BRANCH_IDS = tuple(instance_to_class)
        print(f"[tail:{mode}] branch created {next_id} instances from {len(SAGA20_CLASSES)} classes")
        if mode == "addonly":
            # Hand the main pipeline an empty label map so it cannot touch the
            # global partition; the instances are merged in after the k-NN vote
            # and the <10 filter, and only onto points still marked background.
            global BRANCH_LABELS, BRANCH_CLASSES
            BRANCH_LABELS = output.clone()
            BRANCH_CLASSES = dict(instance_to_class)
            return torch.full_like(output, -1), instance_to_class
        return output, instance_to_class

    def _merge_addonly(base: np.ndarray, source: np.ndarray, target: np.ndarray) -> int:
        """Write branch labels onto background points only; return how many were written."""
        if BRANCH_LABELS is None or not BRANCH_CLASSES:
            return 0
        maximum_main = int(source.max()) if bool((source >= 0).any()) else -1
        local = BRANCH_LABELS.detach().cpu().numpy()
        written = 0
        for local_id in BRANCH_CLASSES:
            global_id = maximum_main + 1 + int(local_id)
            mask = (local == int(local_id)) & (base == -1)
            if not mask.any():
                continue
            target[mask] = global_id
            written += int(mask.sum())
        return written

    def knn_guard(xyz_scene, source_labels, k=256, min_count=10, **kwargs):
        result = original_knn(xyz_scene, source_labels, k=k, min_count=min_count, **kwargs)
        source = np.asarray(source_labels.detach().cpu() if hasattr(source_labels, "detach")
                            else source_labels)
        if mode == "addonly":
            after_knn = np.array(result.after_knn, dtype=np.int64, copy=True)
            after_filter = np.array(result.after_filter, dtype=np.int64, copy=True)
            before_global = after_filter.copy()
            written = _merge_addonly(before_global, source, after_filter)
            comparison = before_global >= 0
            if not np.array_equal(after_filter[comparison], before_global[comparison]):
                raise RuntimeError("add-only merge altered a globally labelled point")
            print(f"[tail:addonly] added {written} points while leaving "
                  f"{int(comparison.sum())} global points untouched")
            return LegacyKNNFilterResult(
                after_knn=after_knn, after_filter=after_filter,
                k_effective=result.k_effective, min_count=result.min_count,
                instance_count_before_filter=result.instance_count_before_filter,
                instance_count_after_filter=int(len(np.unique(after_filter[after_filter >= 0]))),
                removed_instance_ids=result.removed_instance_ids)
        if not BRANCH_IDS:
            return result
        after_knn = np.array(result.after_knn, dtype=np.int64, copy=True)
        after_filter = np.array(result.after_filter, dtype=np.int64, copy=True)
        for branch_id in BRANCH_IDS:
            mask = source == branch_id
            after_knn[mask] = branch_id
            after_filter[mask] = branch_id
        return LegacyKNNFilterResult(
            after_knn=after_knn, after_filter=after_filter,
            k_effective=result.k_effective, min_count=result.min_count,
            instance_count_before_filter=result.instance_count_before_filter,
            instance_count_after_filter=int(len(np.unique(after_filter[after_filter >= 0]))),
            removed_instance_ids=tuple(
                value for value in result.removed_instance_ids if value not in BRANCH_IDS))

    def filter_guard(labels, min_count=10):
        filtered, removed = original_filter(labels, min_count=min_count)
        source = np.asarray(labels.detach().cpu() if hasattr(labels, "detach") else labels)
        if mode == "addonly":
            merged = np.array(filtered, dtype=np.int64, copy=True)
            _merge_addonly(np.array(filtered, dtype=np.int64, copy=True), source, merged)
            return merged, removed
        if not BRANCH_IDS:
            return filtered, removed
        filtered = np.array(filtered, dtype=np.int64, copy=True)
        for branch_id in BRANCH_IDS:
            filtered[source == branch_id] = branch_id
        return filtered, tuple(value for value in removed if value not in BRANCH_IDS)

    pp.cluster_other_classes = branch
    if protect:
        pp.legacy_knn_filter = knn_guard
        pp.legacy_filter_small_clusters = filter_guard
    elif mode == "addonly":
        pp.legacy_knn_filter = knn_guard
        pp.legacy_filter_small_clusters = filter_guard
    sys.argv = [sys.argv[0]] + argv
    return pp.main()


if __name__ == "__main__":
    raise SystemExit(main())
