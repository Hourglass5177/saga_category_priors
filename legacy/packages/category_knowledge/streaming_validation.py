"""Paired full-validation diagnostics on augmented annotated CAD objects."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from .integration import apply_local_decision, match_to_decision
from .model import build_costs, query_pairs
from .samples import _semantic_keys
from .solver import solve_match
from .types import TargetState


MODES = ("generic", "node", "structure")


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def membership_counts(predicted, truth, weights):
    predicted, truth, weights = np.asarray(predicted, bool), np.asarray(truth, bool), np.asarray(weights, float)
    return {"tp": float(weights[predicted & truth].sum()), "fp": float(weights[predicted & ~truth].sum()),
            "fn": float(weights[~predicted & truth].sum()), "tn": float(weights[~predicted & ~truth].sum())}


def membership_rates(counts):
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    return {"iou": _ratio(tp, tp + fp + fn), "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn), "accuracy": _ratio(tp + tn, tp + fp + fn + tn)}


def sample_target(sample, concept):
    graph = sample.regions
    if "simulated_initial_g2_ids" not in graph.metadata:
        raise ValueError("evaluation requires the exact saved simulated initial membership")
    initial = np.asarray(graph.metadata["simulated_initial_g2_ids"], np.int64)
    if not np.isin(initial, graph.original_ids).all():
        raise ValueError("saved initial membership is outside the candidate domain")
    return TargetState(graph.target_uid, "augmented-cad-validation", "whole", initial,
                       physical_owner_uid=sample.physical_object_uid, category_hypotheses=[concept],
                       metadata={"split": "validation", "physical_object_uid": sample.physical_object_uid,
                                 "category_input_source": "known annotated CAD object category; diagnostic condition"})


def _annotation_truth(sample, query, reference):
    source_graphs = np.asarray(sample.regions.metadata["source_graph_uids"])
    source_parts = np.asarray(sample.regions.metadata["source_annotated_parts"], np.int64)
    identities, allowed = [], []
    query_keys = _semantic_keys(query)
    reference_keys = _semantic_keys(reference) if reference is not None else []
    for region in range(sample.regions.region_count):
        take = sample.regions.point_regions == region
        sources = set(zip(source_graphs[take].tolist(), source_parts[take].tolist()))
        identities.append(sources)
        if sample.owner_labels[region] != 0 or len(sources) != 1:
            allowed.append(None)
            continue
        graph_uid, part = next(iter(sources))
        if graph_uid != query.uid:
            raise ValueError("target annotation provenance differs from evaluation query")
        allowed.append({position for position, key in enumerate(reference_keys) if key == query_keys[part]})
    return identities, allowed


def _metrics(sample, query, reference, match, predicted_ids, *, correspondence_enabled):
    regions = sample.regions
    owners = np.asarray([{"target": 0, "external": 1, "unknown": 2}[value] for value in match.owners])
    owners[np.asarray(match.diagnostics.get("conflict_regions", []), np.int64)] = 2
    confusion = np.zeros((3, 3), np.int64)
    for truth, predicted in zip(sample.owner_labels, owners):
        if truth >= 0:
            confusion[int(truth), int(predicted)] += 1
    source_objects = np.asarray(regions.metadata["source_object_uids"])
    truth = source_objects == sample.physical_object_uid
    weights = np.asarray(regions.metadata.get("point_sample_weights", np.ones(len(truth))), float)
    predicted = np.isin(regions.original_ids, predicted_ids)
    counts = membership_counts(predicted, truth, weights)
    identities, allowed = _annotation_truth(sample, query, reference)
    correct = np.zeros(regions.region_count, bool)
    correspondence_total = 0
    if correspondence_enabled:
        for region, values in enumerate(allowed):
            if values is None:
                continue
            correspondence_total += 1
            part = match.matched_parts[region]
            correct[region] = owners[region] == 0 and ((part in values) if values else part is None)
    structure_total = structure_correct = 0
    if correspondence_enabled:
        for i, k in query_pairs(regions):
            if not allowed[i] or not allowed[k]:
                continue
            structure_total += 1
            structure_correct += int(correct[i] and correct[k]
                                      and ((match.matched_parts[i] == match.matched_parts[k]) == (identities[i] == identities[k])))
    return {"membership_weighted_counts": counts, "membership": membership_rates(counts),
            "owner_region_confusion": confusion.tolist(), "owner_region_accuracy": _ratio(np.trace(confusion), confusion.sum()),
            "unknown_regions": int(np.sum(owners == 2)), "regions": regions.region_count,
            "correspondence_correct": int(correct.sum()), "correspondence_total": correspondence_total,
            "correspondence_accuracy": _ratio(correct.sum(), correspondence_total),
            "structure_correct": structure_correct, "structure_total": structure_total,
            "structure_compatibility": _ratio(structure_correct, structure_total)}


def input_fingerprint(sample, target, references):
    digest = sha256()
    for values in (sample.regions.original_ids, sample.regions.xyz, sample.regions.point_regions,
                   sample.regions.region_features, sample.regions.region_geometry, sample.regions.observations,
                   sample.regions.text_features, target.initial_g2_ids):
        values = np.ascontiguousarray(values)
        digest.update(str((values.shape, values.dtype)).encode())
        digest.update(values.tobytes())
    digest.update(json.dumps(sample.regions.metadata.get("hierarchy", {}), sort_keys=True).encode())
    digest.update(json.dumps([graph.uid for graph in references]).encode())
    return digest.hexdigest()


def evaluate_sample(model, sample, query, references, *, top_k=3, time_limit=10., change_weight=.1):
    """Infer three modes from identical region/G2 inputs and shared references."""
    target = sample_target(sample, query.concept)
    references = list(references)
    if any(str(graph.metadata.get("split", "")).casefold() not in {"train", "training"} for graph in references):
        raise ValueError("validation retrieval must use training objects only")
    if any(graph.provenance.get("physical_object_uid", graph.metadata.get("physical_object_uid")) == sample.physical_object_uid
           for graph in references):
        raise ValueError("validation query leaked into retrieved references")
    fingerprint = input_fingerprint(sample, target, references)
    scoring_started = perf_counter()
    costs = [(reference, build_costs(model, sample.regions, reference, top_k=top_k)) for reference in references]
    generic_costs = build_costs(model, sample.regions, None, top_k=top_k)
    scoring_seconds = perf_counter() - scoring_started
    rows = {}
    for mode in MODES:
        started = perf_counter()
        alternatives = []
        for reference, value in ([(None, generic_costs)] if mode == "generic" else costs or [(None, generic_costs)]):
            match = solve_match(sample.regions, reference, value, mode=mode, top_k=top_k,
                                time_limit=time_limit, change_weight=change_weight)
            alternatives.append((reference, match))
        feasible = [(reference, match) for reference, match in alternatives if match.energy is not None]
        reference, selected = min(feasible, key=lambda value: value[1].energy) if feasible else alternatives[0]
        tied = [match for _, match in feasible if abs(match.energy - selected.energy) <= 1e-6]
        conflict_regions = [region for region in range(sample.regions.region_count)
                            if len({match.owners[region] for match in tied}) > 1]
        selected = replace(selected, diagnostics={**selected.diagnostics, "conflict_regions": conflict_regions})
        members = apply_local_decision(target, match_to_decision(target, sample.regions, selected))
        rows[mode] = {**_metrics(sample, query, reference, selected, members, correspondence_enabled=mode != "generic"),
                      "reference_uid": reference.uid if reference is not None else None,
                      "match_status": selected.status, "solver_status": selected.diagnostics.get("solver_status"),
                      "solver_reason": selected.diagnostics.get("reason"), "seconds": perf_counter() - started,
                      "solver_calls": len(alternatives),
                      "solver_limit_calls": sum(match.diagnostics.get("solver_status") == 1 for _, match in alternatives),
                      "solver_preserved_calls": sum(match.status == "preserved" for _, match in alternatives),
                      "solver_optimal_calls": sum(match.status == "optimal" for _, match in alternatives),
                      "solver_alternatives": [{"reference_uid": graph.uid if graph is not None else None,
                                               "status": match.status, "solver_status": match.diagnostics.get("solver_status"),
                                               "reason": match.diagnostics.get("reason"), "energy": match.energy}
                                              for graph, match in alternatives],
                      "conflict_regions": len(conflict_regions), "member_count": len(members)}
    if input_fingerprint(sample, target, references) != fingerprint:
        raise ValueError("inference changed the paired evaluation inputs")
    weights = np.asarray(sample.regions.metadata.get("point_sample_weights", np.ones(len(sample.regions.original_ids))), float)
    truth = np.asarray(sample.regions.metadata["source_object_uids"]) == sample.physical_object_uid
    baseline = membership_counts(np.isin(sample.regions.original_ids, target.initial_g2_ids), truth, weights)
    return {"query_graph_uid": query.uid, "physical_object_uid": sample.physical_object_uid,
            "augmentation": sample.metadata["augmentation"], "input_sha256": fingerprint,
            "scoring_seconds": scoring_seconds,
            "retrieved_reference_uids": [graph.uid for graph in references], "initial_member_count": len(target.initial_g2_ids),
            "baseline_weighted_counts": baseline, "baseline": membership_rates(baseline), "modes": rows}


def aggregate_rows(rows, *, expected_object_uids, expected_graph_uids, augmentations):
    rows = list(rows)
    expected_objects, expected_graphs = set(expected_object_uids), set(expected_graph_uids)
    seen_objects = {row["physical_object_uid"] for row in rows}
    samples = [sample for row in rows for sample in row["samples"]]
    seen_graphs = {sample["query_graph_uid"] for sample in samples}
    keys = [(sample["query_graph_uid"], sample["augmentation"]) for sample in samples]
    expected_keys = {(uid, index) for uid in expected_graphs for index in range(augmentations)}
    coverage = {"expected_physical_objects": len(expected_objects), "processed_physical_objects": len(seen_objects),
                "expected_graphs": len(expected_graphs), "processed_graphs": len(seen_graphs),
                "expected_samples": len(expected_graphs) * augmentations, "processed_samples": len(samples),
                "complete": seen_objects == expected_objects and seen_graphs == expected_graphs
                            and len(rows) == len(seen_objects) and len(keys) == len(set(keys)) and set(keys) == expected_keys,
                "missing_physical_objects": sorted(expected_objects - seen_objects)}
    output = {"domain": "augmented annotated CAD; same validation split used for model selection",
              "independent_test": False, "real_scene_generalization": False,
              "protocol": {"full_context_features_before_augmentation": True,
                           "frozen_feature_context": "complete original annotated object before visibility/fragments",
                           "partial_input_reencoded": False,
                           "interpretation": "matcher mechanism diagnostic, not end-to-end occlusion perception or real-scene generalization"},
              "category_condition": "known CAD category supplied as retrieval hypothesis",
              "point_weighting": "inverse per-annotation-part feature sampling; retained augmented surface only",
              "correspondence_definition": "correct target owner and semantic-path valid part or valid null against selected reference",
              "structure_definition": "correct correspondences with same/different annotated part identity on query edges",
              "solver_limit_definition": "SciPy status 1 with configured time limit; counted for all retrieved alternatives",
              "coverage": coverage, "modes": {}}
    output["prototype_missing_samples"] = sum(not sample["retrieved_reference_uids"] for sample in samples)
    def summed_counts(values):
        return {key: float(sum(value[key] for value in values)) for key in ("tp", "fp", "fn", "tn")}
    baseline = summed_counts([sample["baseline_weighted_counts"] for sample in samples])
    output["baseline"] = {"counts": baseline, **membership_rates(baseline)}
    for mode in MODES:
        values = [sample["modes"][mode] for sample in samples]
        counts = summed_counts([value["membership_weighted_counts"] for value in values])
        confusion = np.sum([value["owner_region_confusion"] for value in values], axis=0) if values else np.zeros((3, 3), int)
        corr_correct, corr_total = (sum(value[key] for value in values) for key in ("correspondence_correct", "correspondence_total"))
        pair_correct, pair_total = (sum(value[key] for value in values) for key in ("structure_correct", "structure_total"))
        object_ious = []
        for row in rows:
            object_counts = summed_counts([sample["modes"][mode]["membership_weighted_counts"] for sample in row["samples"]])
            iou = membership_rates(object_counts)["iou"]
            if iou is not None:
                object_ious.append(iou)
        output["modes"][mode] = {"membership_counts": counts, **membership_rates(counts),
                                  "mean_object_iou": float(np.mean(object_ious)) if object_ious else None,
                                  "owner_region_confusion": confusion.tolist(),
                                  "owner_region_accuracy": _ratio(np.trace(confusion), confusion.sum()),
                                  "correspondence_correct": corr_correct, "correspondence_total": corr_total,
                                  "correspondence_accuracy": _ratio(corr_correct, corr_total),
                                  "structure_correct": pair_correct, "structure_total": pair_total,
                                  "structure_compatibility": _ratio(pair_correct, pair_total),
                                  **{key: sum(value[key] for value in values) for key in
                                     ("solver_calls", "solver_limit_calls", "solver_preserved_calls", "solver_optimal_calls", "seconds")}}
    return output
