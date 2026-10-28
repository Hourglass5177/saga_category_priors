"""Dynamic concept/part retrieval with explicit target-scope projection."""
from dataclasses import replace
import re
import numpy as np

from .types import KnowledgeGraph, RelationEdge
from .geometry import geometry_descriptors, normalization_parameters


def _words(text):
    return set(re.findall(r"[\w]+", text.casefold().replace("_", " ")))


def scoped_reference(reference, target):
    """Whole-object names cannot expand a part target to the whole prototype."""
    if target.scope_kind == "whole":
        # Explicit excluded semantic branches (e.g. a long telephone cable)
        # remain outside the target even when present in an annotated prototype.
        excluded = set(target.metadata.get("excluded_part_ids", ()))
        excluded_names = [_words(x) for x in target.metadata.get("excluded_part_descriptions", [])]
        excluded.update(reference.part_ids[i] for i, name in enumerate(reference.part_names)
                        if any(words <= _words(name) for words in excluded_names))
        while True:
            more = excluded | {reference.part_ids[i] for i, parent in enumerate(reference.parent_ids) if parent in excluded}
            if more == excluded:
                break
            excluded = more
        keep = [i for i, name in enumerate(reference.part_ids) if name not in excluded]
    else:
        wanted = _words(target.scope_node)
        roots = [i for i, name in enumerate(reference.part_names)
                 if _words(name) == wanted or name in target.metadata.get("scope_aliases", [])]
        # Object categories (e.g. "lamp") are never aliases of the fixed part
        # scope ("shade"). Only explicitly declared scope aliases may expand it.
        for alias in target.metadata.get("scope_aliases", []):
            roots += [i for i, name in enumerate(reference.part_names) if _words(name) == _words(alias)]
        keep = set(roots)
        while True:
            parents = {reference.part_ids[i] for i in keep}
            enlarged = keep | {i for i, p in enumerate(reference.parent_ids) if p in parents}
            if enlarged == keep:
                break
            keep = enlarged
        keep = sorted(keep)
    if not keep:
        return None
    if len(keep) == len(reference.part_names):
        return reference
    mapping = {old: new for new, old in enumerate(keep)}
    allowed = {reference.part_ids[i] for i in keep}
    point_mask = np.isin(reference.point_parts, keep)
    parts = np.asarray([mapping[int(p)] for p in reference.point_parts[point_mask]], np.int64)
    points = reference.points[point_mask]
    weights = np.asarray(reference.metadata.get("point_sample_weights", np.ones(len(reference.points))), np.float32)
    if weights.shape != (len(reference.points),) or np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("scoped reference sampling weights must align with source points")
    weights = weights[point_mask]
    point_metadata = {}
    for key in ("point_sample_weights", "source_point_indices"):
        if key in reference.metadata:
            values = np.asarray(reference.metadata[key])
            if values.shape != point_mask.shape:
                raise ValueError("scoped reference point metadata must align with source points")
            point_metadata[key] = values[point_mask].tolist()
    normalization = normalization_parameters(points)
    geometry = np.zeros((len(keep), reference.part_geometry.shape[1]), np.float32)
    geometry_valid = np.zeros_like(geometry, dtype=bool)
    features, feature_valid = reference.part_features[keep].copy(), reference.feature_valid[keep].copy()
    children = {name: set() for name in reference.part_ids}
    for child, parent in zip(reference.part_ids, reference.parent_ids):
        if parent is not None:
            children[parent].add(child)
    suppressed = []
    for original in keep:
        part_id = reference.part_ids[original]
        descendants, pending = {part_id}, list(children[part_id])
        while pending:
            child = pending.pop()
            if child not in descendants:
                descendants.add(child)
                pending.extend(children[child])
        local = mapping[original]
        descendant_indices = [mapping[i] for i in keep if reference.part_ids[i] in descendants]
        selected = np.isin(parts, descendant_indices)
        member_points = points[selected]
        if len(member_points):
            geometry[local] = geometry_descriptors(member_points, np.zeros(len(member_points), np.int64),
                                                   normalization=normalization, point_weights=weights[selected])[0]
            geometry[local, 9] = weights[selected].sum() / weights.sum()
            geometry_valid[local] = True
        if children[part_id]:
            # A parent embedding can contain excluded descendant surfaces. The
            # graph stores pooled features only, so exact repooling is impossible.
            features[local] = 0
            feature_valid[local] = False
            suppressed.append(part_id)
    return replace(reference, uid=reference.uid + ":scope:" + target.scope_node,
                   scope_node=target.scope_node, part_names=[reference.part_names[i] for i in keep],
                   part_ids=[reference.part_ids[i] for i in keep],
                   parent_ids=[p if p in allowed else None for p in (reference.parent_ids[i] for i in keep)],
                   part_features=features, part_geometry=geometry,
                   text_features=reference.text_features[keep], feature_valid=feature_valid,
                   geometry_valid=geometry_valid, points=points, point_parts=parts,
                   edges=[RelationEdge(mapping[e.source], mapping[e.target], e.kind, e.attributes, e.provenance)
                          for e in reference.edges if e.source in mapping and e.target in mapping],
                   metadata={**reference.metadata, **point_metadata,
                             "physical_object_uid": reference.metadata.get("physical_object_uid", reference.uid),
                             "scope_projection_of": reference.uid, "normalization": normalization,
                             "full_object_normalization": normalization,
                             "scope_geometry_uses_sampled_points": reference.metadata.get("feature_sampling") == "stratified_annotation_rows",
                             "full_reference_geometry_preserved": False,
                             "geometry_scope": "retained_annotation_points_including_descendants",
                             "suppressed_parent_feature_ids": suppressed,
                             "parent_feature_status": "missing_without_point_features" if suppressed else "no_parent_repooling_required"})


def retrieve_references(target, regions, bank, *, top_k=3, excluded_object_ids=()):
    """Rank real variants; absence of a plausible prototype is a valid result.

    Semantic aliases stored by the dataset/VLM and dynamic text vectors are
    optional. Feature similarity alone is used only for explicitly enabled
    cross-concept fragment retrieval, never to fabricate a category identity.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    excluded = set(excluded_object_ids) | {target.target_uid}
    if target.metadata.get("physical_object_uid"):
        excluded.add(target.metadata["physical_object_uid"])
    query_split = str(target.metadata.get("split", target.metadata.get("dataset_split", ""))).casefold()
    evaluation_query = query_split in {"val", "validation", "test", "eval", "evaluation"}
    queries = [_words(x) for x in target.category_hypotheses + [target.scope_node]]
    rows = []
    for graph in bank:
        physical = graph.metadata.get("physical_object_uid", graph.uid)
        if physical in excluded or graph.uid in excluded or graph.metadata.get("scope_projection_of") in excluded:
            continue
        # Early-stop and heldout objects never silently enter a diagnostic bank.
        if str(graph.metadata.get("split", "")).casefold() in {"val", "validation", "test", "eval", "evaluation"}:
            continue
        text_hypothesis = (graph.metadata.get("knowledge_kind") == "text_hypothesis"
                           and graph.metadata.get("training_allowed") is False
                           and not len(graph.points) and not graph.feature_valid.any()
                           and not graph.geometry_valid.any())
        if evaluation_query and str(graph.metadata.get("split", "")).casefold() != "train" and not text_hypothesis:
            continue
        reference = scoped_reference(graph, target)
        if reference is None:
            continue
        terms = [graph.concept] + list(graph.metadata.get("aliases", []))
        if target.scope_kind == "part":
            terms += reference.part_names
        semantic = max((len(q & _words(t)) / max(1, len(q | _words(t)))
                        for q in queries for t in terms), default=0.)
        similarity = 0.
        if regions.feature_valid.any() and reference.feature_valid.any():
            q = regions.region_features[regions.feature_valid].mean(0)
            z = reference.part_features[reference.feature_valid].mean(0)
            similarity = float(q @ z / max(np.linalg.norm(q) * np.linalg.norm(z), 1e-12))
        if semantic == 0 and not target.metadata.get("allow_cross_concept_fragments", False):
            continue
        rows.append((semantic + .1 * similarity, reference))
    return [r for _, r in sorted(rows, key=lambda row: (-row[0], row[1].uid))[:top_k]]
