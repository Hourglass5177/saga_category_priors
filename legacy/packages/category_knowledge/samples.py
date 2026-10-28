"""Supervised partial-object examples from annotated shapes and frozen features.

Visibility/noisy observations below are training augmentations, not renderings
or claimed scene measurements. Every label traces to annotated point_parts and
physical object identity. A random subset of unambiguous visible part names is
an explicitly simulated semantic input, separate from correspondence/owner GT.
Missing names and mixed regions never receive fabricated text embeddings.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .geometry import geometry_descriptors, normalization_parameters, normalize_xyz
from .hierarchy import attach_observed_hierarchy
from .pooling import pool_annotated_features
from .training import TrainingSample
from .types import KnowledgeGraph, RegionGraph, RelationEdge, PART_DIM, OBSERVATION_DIM


@dataclass
class AugmentationConfig:
    max_points: int = 2048
    visible_fraction: tuple[float, float] = (.45, .9)
    dropout: float = .1
    max_fragments: int = 3
    merge_probability: float = .25
    distractor_probability: float = 1.0
    max_distractor_parts: int = 2
    max_relation_labels: int = 256
    simulated_name_probability: float = .5

    def __post_init__(self):
        if (self.max_points < 4 or self.max_fragments < 1 or self.max_distractor_parts < 1
                or self.max_relation_labels < 0 or len(self.visible_fraction) != 2
                or not 0 < self.visible_fraction[0] <= self.visible_fraction[1] <= 1
                or any(not 0 <= x <= 1 for x in (self.dropout, self.merge_probability,
                                               self.distractor_probability, self.simulated_name_probability))):
            raise ValueError("invalid augmentation configuration")


def physical_uid(graph: KnowledgeGraph) -> str:
    value = graph.provenance.get("physical_object_uid", graph.metadata.get("physical_object_uid"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{graph.uid}: explicit physical_object_uid is required; filenames are not object identity")
    return value


def _annotation_source(graph):
    value = graph.provenance.get("annotation_source", graph.metadata.get("annotation_source"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{graph.uid}: explicit annotation_source is required")
    if any(token in value.lower() for token in ("cluster", "predicted", "pseudo")):
        raise ValueError("automatic clustering/predictions cannot supply part ground truth")
    return value


def split_objects(graphs, *, validation_fraction=.2, seed=0):
    """Keep all scopes/variants of one physical object in one split."""
    graphs = list(graphs)
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    uids = sorted({physical_uid(g) for g in graphs})
    if len(uids) < 2:
        raise ValueError("at least two independent physical objects are required")
    rng = np.random.default_rng(seed)
    count = min(len(uids) - 1, max(1, int(round(len(uids) * validation_fraction))))
    validation = set(rng.choice(uids, count, replace=False).tolist())
    return ([g for g in graphs if physical_uid(g) not in validation],
            [g for g in graphs if physical_uid(g) in validation])


def _features(graph, lookup):
    if not isinstance(lookup, Mapping) or graph.uid not in lookup:
        raise ValueError(f"missing frozen point features for {graph.uid}")
    value = lookup[graph.uid]
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.suffix.lower() != ".npy":
            raise ValueError("point feature paths must be .npy (N×448, no pickle)")
        value = np.load(path, allow_pickle=False, mmap_mode="r")
    value = np.asarray(value, np.float32)
    if value.shape != (len(graph.points), PART_DIM) or not np.isfinite(value).all():
        raise ValueError(f"{graph.uid}: frozen point features must align with annotated points as N×448")
    if not len(value) or not np.any(np.linalg.norm(value, axis=1) > 0):
        raise ValueError(f"{graph.uid}: usable frozen features and annotated surface points are required")
    return value


def _semantic_keys(graph):
    values = graph.metadata.get("part_semantic_paths", graph.part_names)
    if len(values) != len(graph.part_names):
        raise ValueError("part_semantic_paths must align with annotated parts")
    result = []
    for value in values:
        components = value if isinstance(value, (list, tuple)) else str(value).split("/")
        components = [" ".join(str(x).replace("_", " ").casefold().split()) for x in components]
        # Dataset root category is context, not a part role. Keep the remaining
        # annotated parent path so equal names under different parents differ.
        if len(components) > 1 and components[0] == graph.concept.replace("_", " ").casefold():
            components = components[1:]
        result.append("/".join(components))
    return result


def _reference_with_features(graph, lookup):
    features = _features(graph, lookup)
    result = deepcopy(graph)
    result.part_features, result.feature_valid = pool_annotated_features(
        graph, features, point_weights=graph.metadata.get("point_sample_weights"))
    return result


def _simulated_visible_text(graphs, annotated_regions, rng, probability):
    """Drop out real annotated names; do not infer names from reference matches.

    Inputs reuse each source object's existing frozen text vectors. An exact
    visible part annotation supplies a simulated name even for a foreign object;
    this conveys a part role, never its target/external ownership. Mixed parts,
    missing vectors and missing semantic names remain unknown.
    """
    dimensions = {graph.text_features.shape[1] for graph in graphs.values()
                  if graph.text_features.shape[1]}
    if len(dimensions) > 1:
        raise ValueError("simulated query names require one frozen text encoder dimension")
    dimension = next(iter(dimensions), 0)
    names = ["unknown"] * len(annotated_regions)
    text = np.zeros((len(names), dimension), np.float32)
    sources = []
    for region, annotated in enumerate(annotated_regions):
        if len(annotated) != 1:
            continue
        graph_uid, part = next(iter(annotated))
        graph = graphs[graph_uid]
        name = graph.part_names[part].strip()
        if (not name or name.casefold() in {"unknown", "unlabeled", "unlabelled"}
                or graph.text_features.shape[1] != dimension or not dimension):
            continue
        vector = graph.text_features[part]
        if not np.linalg.norm(vector) or rng.random() >= probability:
            continue
        names[region], text[region] = name, vector
        sources.append({"region_id": region, "source_graph_uid": graph_uid,
                        "source_part_id": graph.part_ids[part],
                        "annotation_source": _annotation_source(graph),
                        "input_kind": "simulated_known_visible_semantics"})
    return names, text, sources


def _rotation(rng):
    matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(matrix) < 0:
        matrix[:, 0] *= -1
    return matrix


def _visible_indices(graph, rng, config):
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    projection = normalize_xyz(graph.points, graph.metadata.get("full_object_normalization")) @ direction
    fraction = rng.uniform(*config.visible_fraction)
    selected = np.flatnonzero(projection >= np.quantile(projection, 1 - fraction))
    selected = selected[rng.random(len(selected)) >= config.dropout]
    if not len(selected):
        selected = np.array([int(np.argmax(projection))])
    if len(selected) > config.max_points:
        selected = rng.choice(selected, config.max_points, replace=False)
    return np.sort(selected)


def _fragment_labels(xyz, source_uids, source_parts, rng, config):
    labels = np.full(len(xyz), -1, np.int64)
    counter = 0
    for uid, part in sorted(set(zip(source_uids, source_parts.tolist()))):
        index = np.flatnonzero((source_uids == uid) & (source_parts == part))
        count = int(rng.integers(1, min(config.max_fragments, max(1, len(index) // 4)) + 1))
        order = index[np.argsort(xyz[index] @ rng.normal(size=3), kind="stable")]
        for fragment in np.array_split(order, count):
            labels[fragment] = counter
            counter += 1
    merged = False
    if counter > 1 and rng.random() < config.merge_probability:
        centers = np.stack([xyz[labels == i].mean(0) for i in range(counter)])
        distance = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        np.fill_diagonal(distance, np.inf)
        # Prefer a real grouping mistake across annotated part/object IDs.
        truth = [set(zip(source_uids[labels == i], source_parts[labels == i].tolist())) for i in range(counter)]
        for i in range(counter):
            for j in range(counter):
                if truth[i] == truth[j]:
                    distance[i, j] = np.inf
        if np.isfinite(distance).any():
            i, j = np.unravel_index(np.argmin(distance), distance.shape)
            labels[labels == j] = i
            merged = True
    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int64), merged


def _geometric_edges(xyz, labels):
    count = int(labels.max()) + 1
    if count < 2:
        return []
    centers = np.stack([xyz[labels == i].mean(0) for i in range(count)])
    distance = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    pairs = {tuple(sorted((i, int(j)))) for i in range(count)
             for j in np.argsort(distance[i], kind="stable")[:min(3, count - 1)]}
    return [RelationEdge(i, j, "geometric_adjacency", {"center_distance": float(distance[i, j])},
                         "geometry_knn_not_physical_contact") for i, j in sorted(pairs)]


def _simulated_observations(is_target, labels, rng, point_weights=None):
    count = int(labels.max()) + 1
    views = int(rng.integers(2, 5))
    visible = rng.random((views, len(labels))) < .8
    target = (rng.random(visible.shape) < np.where(is_target, .75, .25)[None, :]) & visible
    external = (rng.random(visible.shape) < np.where(is_target, .12, .72)[None, :]) & visible
    initial = rng.random(len(labels)) < np.where(is_target, .7, .3)
    result = np.zeros((count, OBSERVATION_DIM), np.float32)
    weights = np.ones(len(labels), np.float32) if point_weights is None else np.asarray(point_weights, np.float32)
    for i in range(count):
        take = labels == i
        weight = weights[take][None, :]
        mass = (visible[:, take] * weight).sum()
        if mass:
            result[i, 0] = (target[:, take] * weight).sum() / mass
            result[i, 1] = (external[:, take] * weight).sum() / mass
            result[i, 4] = ((target[:, take] & external[:, take]) * weight).sum() / mass
        result[i, 2] = np.log1p(mass / weights[take].sum())
        result[i, 3] = np.average(initial[take], weights=weights[take])
        result[i, 5] = np.log1p(np.any(visible[:, take], axis=1).sum())
        result[i, 6] = target[:, take].any()
        result[i, 7] = external[:, take].any()
    return result, initial


def _exact_part_map(query, reference):
    """Prove shared annotation IDs before using exact same-object supervision."""
    if physical_uid(query) != physical_uid(reference):
        return None
    if query.uid != reference.uid and _annotation_source(query) != _annotation_source(reference):
        return None  # Equal physical IDs alone do not establish an annotation-ID namespace.
    if reference.metadata.get("scope_projection_of"):
        return None  # A cropped reference is not the complete annotated training object.
    lookup = {part_id: index for index, part_id in enumerate(reference.part_ids)}
    if not set(query.part_ids) <= set(lookup):
        return None
    query_keys, reference_keys = _semantic_keys(query), _semantic_keys(reference)
    mapping = {index: lookup[part_id] for index, part_id in enumerate(query.part_ids)}
    if any(query_keys[index] != reference_keys[position] for index, position in mapping.items()):
        return None
    return mapping


def _sample_relation_labels(edges, owners, truth_parts, semantic_candidates, reference_count, rng, max_labels):
    """Sample the original ordered Cartesian products without materializing them."""
    blocks, total = [], 0
    for edge in edges:
        i, k = edge.source, edge.target
        if owners[i] == 2 or owners[k] == 2 or len(truth_parts[i]) != 1 or len(truth_parts[k]) != 1:
            continue
        left = set(semantic_candidates[i])
        right = set(semantic_candidates[k])
        # Preserve both draws, including for a zero label budget. The following
        # semantic-name and hierarchy augmentations share this generator.
        left.add(int(rng.integers(reference_count)))
        right.add(int(rng.integers(reference_count)))
        left, right = sorted(left), sorted(right)
        total += len(left) * len(right)
        blocks.append((total, i, k, left, right))
    positions = (sorted(rng.choice(total, max_labels, replace=False))
                 if total > max_labels else range(total))
    labels, block_index, start = [], 0, 0
    for position in positions:
        while position >= blocks[block_index][0]:
            start = blocks[block_index][0]
            block_index += 1
        _, i, k, left, right = blocks[block_index]
        offset = int(position) - start
        j, l = left[offset // len(right)], right[offset % len(right)]
        same_source_part = truth_parts[i] == truth_parts[k]
        compatible = (owners[i] == owners[k] == 0 and j in semantic_candidates[i]
                      and l in semantic_candidates[k] and ((j == l) == same_source_part))
        labels.append((i, k, j, l, int(compatible)))
    return labels


def _make_one(query, reference, pool, lookup, rng, config, augmentation_index, split, *, exact_part_map=None):
    query_uid = physical_uid(query)
    query_features = _features(query, lookup)
    indices = _visible_indices(query, rng, config)
    xyz = normalize_xyz(query.points, query.metadata.get("full_object_normalization"))[indices] @ _rotation(rng)
    features = query_features[indices].copy()
    source_uid = np.full(len(indices), query_uid, dtype=object)
    source_graph_uid = np.full(len(indices), query.uid, dtype=object)
    source_indices = np.asarray(query.metadata.get("source_point_indices", np.arange(len(query.points))), np.int64)[indices]
    point_weights = np.asarray(query.metadata.get("point_sample_weights", np.ones(len(query.points))), np.float32)[indices]
    source_parts = query.point_parts[indices].copy()
    distractors = [g for g in pool if physical_uid(g) != query_uid]
    same_class = [g for g in distractors if g.concept.casefold() == query.concept.casefold()]
    distractor = None
    if distractors and rng.random() < config.distractor_probability:
        choices = same_class or distractors
        distractor = choices[int(rng.integers(len(choices)))]
        distractor_features = _features(distractor, lookup)
        parts = np.unique(distractor.point_parts)
        count = min(config.max_distractor_parts, len(parts))
        chosen = rng.choice(parts, count, replace=False)
        foreign = np.flatnonzero(np.isin(distractor.point_parts, chosen))
        if len(foreign) > config.max_points // 2:
            foreign = rng.choice(foreign, config.max_points // 2, replace=False)
        foreign_xyz = normalize_xyz(distractor.points, distractor.metadata.get("full_object_normalization"))[foreign] @ _rotation(rng)
        shift = rng.normal(size=3)
        shift = shift / np.linalg.norm(shift) * rng.uniform(.2, .65)
        xyz = np.concatenate((xyz, foreign_xyz + shift))
        features = np.concatenate((features, distractor_features[foreign]))
        source_uid = np.r_[source_uid, np.full(len(foreign), physical_uid(distractor), object)]
        source_graph_uid = np.r_[source_graph_uid, np.full(len(foreign), distractor.uid, object)]
        source_indices = np.r_[source_indices, np.asarray(distractor.metadata.get(
            "source_point_indices", np.arange(len(distractor.points))), np.int64)[foreign]]
        foreign_weights = np.asarray(distractor.metadata.get("point_sample_weights", np.ones(len(distractor.points))), np.float32)[foreign]
        point_weights = np.r_[point_weights, foreign_weights]
        source_parts = np.r_[source_parts, distractor.point_parts[foreign]]
    labels, merged = _fragment_labels(xyz, source_uid, source_parts, rng, config)
    count = int(labels.max()) + 1
    region_features = np.stack([np.average(features[labels == i], axis=0, weights=point_weights[labels == i])
                                for i in range(count)])
    norms = np.linalg.norm(region_features, axis=1)
    region_features = np.divide(region_features, norms[:, None], out=np.zeros_like(region_features), where=norms[:, None] > 0)
    normalization = normalization_parameters(xyz)
    observations, initial_membership = _simulated_observations(source_uid == query_uid, labels, rng, point_weights)
    graphs = {query.uid: query}
    if distractor is not None:
        graphs[distractor.uid] = distractor
    semantic_keys = {uid: _semantic_keys(graph) for uid, graph in graphs.items()}
    ref_keys = _semantic_keys(reference)
    owners, correspondences, semantic_candidates, truth_parts = [], [], [], []
    for i in range(count):
        take = labels == i
        identities = set(source_uid[take].tolist())
        owner = 0 if identities == {query_uid} else (1 if query_uid not in identities else 2)
        owners.append(owner)
        annotated = set(zip(source_graph_uid[take].tolist(), source_parts[take].tolist()))
        truth_parts.append(annotated)
        keys = {semantic_keys[g][part] for g, part in annotated}
        possible = {j for j, key in enumerate(ref_keys) if key in keys}
        if exact_part_map is not None and owner == 0:
            possible = {exact_part_map[part] for graph_uid, part in annotated if graph_uid == query.uid}
        semantic_candidates.append(possible)
        correspondences.append(possible if owner == 0 and len(annotated) == 1 else None)
    edges = _geometric_edges(xyz, labels)
    relation_labels = _sample_relation_labels(edges, owners, truth_parts, semantic_candidates,
                                              len(ref_keys), rng, config.max_relation_labels)
    names, text, naming_sources = _simulated_visible_text(
        graphs, truth_parts, rng, config.simulated_name_probability)
    region_graph = RegionGraph(f"{query.uid}:partial:{augmentation_index}", np.arange(len(xyz)), xyz, features,
                              labels, region_features, geometry_descriptors(xyz, labels, normalization=normalization,
                                                                           point_weights=point_weights),
                              observations, edges=edges, region_names=names, text_features=text,
                              feature_valid=norms > 0, normalization=normalization,
                              metadata={"point_domain": "synthetic_training_rows", "source_point_indices": source_indices.tolist(),
                                        "point_sample_weights": point_weights.tolist(),
                                        "simulated_initial_g2_ids": np.flatnonzero(initial_membership).tolist(),
                                        "source_object_uids": source_uid.tolist(), "source_graph_uids": source_graph_uid.tolist(),
                                        "source_annotated_parts": source_parts.tolist(),
                                        "observation_source": "simulated_training_masks; not scene measurements",
                                        "text_input_source": "simulated_known_visible_semantics",
                                        "simulated_name_probability": config.simulated_name_probability,
                                        "simulated_name_sources": naming_sources})
    attach_observed_hierarchy(region_graph, random_state=int(rng.integers(2 ** 31)))
    return TrainingSample(query_uid, region_graph, reference, np.asarray(owners), correspondences,
                          _annotation_source(query), relation_labels,
                          metadata={"split": split, "augmentation": augmentation_index, "visibility": "random_halfspace_and_dropout",
                                    "query_graph_uid": query.uid,
                                    "grouping_error": merged, "distractor_uid": physical_uid(distractor) if distractor else None,
                                    "same_class_distractor": bool(distractor and distractor.concept.casefold() == query.concept.casefold()),
                                    "reference_physical_object_uid": physical_uid(reference),
                                    "reference_graph_uid": reference.uid,
                                    "reference_mode": "same_object_exact" if exact_part_map is not None else "cross_object_semantic",
                                    "reference_is_augmented": False,
                                    "source_object_uids": sorted(set(source_uid.tolist())),
                                    "correspondence_source": ("same physical object annotation part IDs" if exact_part_map is not None
                                                              else "cross physical object annotated semantic paths and point_parts"),
                                    "query_text_input": "simulated_known_visible_semantics",
                                    "named_region_count": len(naming_sources)})


def make_training_samples(query_graphs, reference_graphs, point_feature_lookup, *, seed=0,
                          augmentations=4, split=None, config: AugmentationConfig | None = None):
    """Mix exact same-object and semantic cross-object training correspondences.

    Training alternates complete same-object references on even augmentations
    with other-object references on odd augmentations when both are available.
    Validation uses only independent training-object references. Same-object
    part IDs are supervision, never query geometry, features or parent inputs.
    Distractors come only from query_graphs of the same split. point_feature_lookup
    maps graph.uid to an N×448 array or .npy path aligned to graph.points.
    """
    queries, references = list(query_graphs), list(reference_graphs)
    config = config or AugmentationConfig()
    declared = {str(g.metadata.get("split", "train")).casefold() for g in queries}
    declared = {"validation" if value in {"val", "valid", "validation"} else value for value in declared}
    if split is None:
        if len(declared) != 1:
            raise ValueError("query graphs must belong to one explicit physical-object split")
        split = next(iter(declared))
    if not isinstance(augmentations, int) or augmentations < 1 or split not in {"train", "validation"}:
        raise ValueError("positive integer augmentations and train/validation split are required")
    if not queries or not references:
        raise ValueError("query objects and an annotated training reference bank are required")
    query_uids = {physical_uid(g) for g in queries}
    reference_uids = {physical_uid(g) for g in references}
    if split == "validation" and query_uids & reference_uids:
        raise ValueError("validation query object appears in the reference bank")
    if split == "validation" and any(str(g.metadata.get("split", "train")).casefold() not in {"train", "training"} for g in references):
        raise ValueError("validation reference bank must contain training objects only")
    for graph in [*queries, *references]:
        _annotation_source(graph)
        if not len(graph.points):
            raise ValueError("annotated surface points are required for sample generation")
    prepared = {g.uid: _reference_with_features(g, point_feature_lookup) for g in references}
    rng = np.random.default_rng(seed)
    samples = []
    for query in queries:
        available = [g for g in references if physical_uid(g) != physical_uid(query)]
        exact = []
        if split == "train":
            for graph in references:
                mapping = _exact_part_map(query, graph)
                if mapping is not None:
                    exact.append((graph, mapping))
            exact.sort(key=lambda row: (row[0].uid != query.uid, row[0].uid))
        if not available and not exact:
            raise ValueError(f"{query.uid}: no independent reference or verified complete same-object training reference")
        keys = set(_semantic_keys(query))
        def score(graph):
            return (int(graph.concept.casefold() == query.concept.casefold()), len(keys & set(_semantic_keys(graph))))
        best = max((score(g) for g in available), default=None)
        pool = sorted([g for g in available if score(g) == best], key=lambda g: g.uid)
        for index in range(augmentations):
            use_exact = bool(exact and (index % 2 == 0 or not pool))
            if use_exact:
                graph, part_map = exact[0]
                reference = prepared[graph.uid]
            else:
                reference = prepared[pool[int(rng.integers(len(pool)))].uid]
                part_map = None
            samples.append(_make_one(query, reference, queries, point_feature_lookup, rng, config, index, split,
                                     exact_part_map=part_map))
    return samples


def load_calibration_samples(manifest, reference: KnowledgeGraph, *, max_rows=2048, seed=0):
    """Read existing scene0191/0119 known-pixel owner calibration, never part GT.

    Manifest entries require scene_id, physical_object_uid, camera_uid, npz and
    annotation_source. NPZ arrays: observations[N,8], known_owner[N] (-1/0/1),
    optional known[N]. Paths are relative to the manifest. Unknown is ignored.
    """
    if isinstance(manifest, (str, Path)):
        manifest = Path(manifest)
        base = manifest.parent
        payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
    else:
        base, payload = Path.cwd(), manifest
    rows = payload.get("samples", payload.get("observations", [])) if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or (max_rows is not None and max_rows < 1):
        raise ValueError("calibration manifest requires a sample list and positive max_rows")
    rng = np.random.default_rng(seed)
    result, seen = [], set()
    for entry in rows:
        required = ("scene_id", "physical_object_uid", "camera_uid", "npz", "annotation_source")
        if any(not entry.get(key) for key in required):
            raise ValueError(f"calibration entry requires {required}")
        if entry["scene_id"] not in {"scene0191_00", "scene0119_00"}:
            raise ValueError("only explicitly reserved scene0191_00/scene0119_00 calibration is allowed")
        identity = (entry["physical_object_uid"], entry["camera_uid"])
        if identity in seen:
            raise ValueError("duplicate physical object/camera calibration observation")
        seen.add(identity)
        path = Path(entry["npz"])
        path = path if path.is_absolute() else base / path
        with np.load(path, allow_pickle=False) as arrays:
            observations = np.asarray(arrays["observations"], np.float32)
            owner = np.asarray(arrays["known_owner"])
            if (observations.ndim != 2 or observations.shape[1] != OBSERVATION_DIM or not np.isfinite(observations).all()
                    or owner.shape != (len(observations),) or owner.dtype.kind not in "iu" or not np.isin(owner, [-1, 0, 1]).all()):
                raise ValueError("calibration requires finite N×8 observations and integer known_owner -1/0/1")
            owner = owner.astype(np.int64, copy=True)
            if "known" in arrays:
                known = np.asarray(arrays["known"], bool)
                if known.shape != owner.shape:
                    raise ValueError("known mask must align with owner rows")
                owner[~known] = -1
            original_ids = np.asarray(arrays["gaussian_ids"]) if "gaussian_ids" in arrays else np.arange(len(owner))
            if (original_ids.shape != owner.shape or original_ids.dtype.kind not in "iu" or np.any(original_ids < 0)
                    or len(np.unique(original_ids)) != len(original_ids)):
                raise ValueError("calibration row IDs must be unique, nonnegative and aligned")
        if not np.any(owner >= 0):
            raise ValueError("calibration observation contains no known owner labels")
        index = np.arange(len(owner))
        if max_rows is not None and len(index) > max_rows:
            # Preserve the empirical label frequency, while ensuring at least
            # one known row. This is sampling, not class rebalancing.
            index = np.sort(rng.choice(index, max_rows, replace=False))
            if not np.any(owner[index] >= 0):
                index[0] = int(rng.choice(np.flatnonzero(owner >= 0)))
                index.sort()
        n = len(index)
        features = np.zeros((n, PART_DIM), np.float32)
        regions = RegionGraph(str(entry.get("target_uid", entry["physical_object_uid"])), original_ids[index],
                              np.zeros((n, 3)), features, np.arange(n), features.copy(), np.zeros((n, 12)),
                              observations[index], feature_valid=np.zeros(n, bool), geometry_valid=np.zeros((n, 12), bool),
                              evidence_refs=[{"camera_uid": entry["camera_uid"], "annotation_source": entry["annotation_source"],
                                              "npz": str(path.resolve())}],
                              metadata={"point_domain": entry.get("point_domain", "calibration_pixel_rows"), "source_row_indices": index.tolist()})
        result.append(TrainingSample(str(entry["physical_object_uid"]), regions, reference, owner[index], [None] * n,
                                     str(entry["annotation_source"]),
                                     metadata={"supervision": "owner_only", "scene_id": entry["scene_id"],
                                               "camera_uid": entry["camera_uid"], "annotation_source": entry["annotation_source"],
                                               "unknown_rows_ignored": int(np.sum(owner[index] < 0)),
                                               "source_rows": len(owner), "sampled_rows": n}))
    return result
