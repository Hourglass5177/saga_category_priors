"""Held-out membership summaries and point-aligned review data.

No evaluation function is called by region construction, matching or scene
assembly. Missing reference labels are unknown and excluded from denominators.
"""
from __future__ import annotations

import numpy as np

from .integration import apply_local_decision
from .types import ids


def _score(members, truth, known):
    evaluated = np.intersect1d(members, known)
    positive = np.intersect1d(truth, known)
    tp = len(np.intersect1d(evaluated, positive))
    fp, fn = len(evaluated) - tp, len(positive) - tp
    union = tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn,
            "iou": tp / union if union else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "member_count": len(members), "evaluated_member_count": len(evaluated),
            "unknown_member_count": len(np.setdiff1d(members, known))}


def evaluate_membership(before, after, truth_target, known_ids, decision=None):
    """Compare against the same scoped truth and known domain, never B0 instead of G2."""
    before, after, truth, known = [ids(v) for v in (before, after, truth_target, known_ids)]
    first, last = _score(before, truth, known), _score(after, truth, known)
    added, removed = np.setdiff1d(after, before), np.setdiff1d(before, after)
    result = {"before": first, "after": last,
              "delta_iou": last["iou"] - first["iou"] if first["iou"] is not None and last["iou"] is not None else None,
              "known_count": len(known), "truth_known_count": len(np.intersect1d(truth, known)),
              "added_count": len(added), "removed_count": len(removed),
              "added_true": len(np.intersect1d(added, np.intersect1d(truth, known))),
              "added_false": len(np.intersect1d(added, np.setdiff1d(known, truth))),
              "removed_true": len(np.intersect1d(removed, np.intersect1d(truth, known))),
              "removed_false": len(np.intersect1d(removed, np.setdiff1d(known, truth))),
              "added_unknown": len(np.setdiff1d(added, known)),
              "removed_unknown": len(np.setdiff1d(removed, known))}
    if decision is not None:
        candidate_ids = np.unique(np.concatenate((decision.target_ids, decision.external_ids,
                                                   decision.unknown_ids, decision.conflict_ids)))
        undecided = np.union1d(decision.unknown_ids, decision.conflict_ids)
        result["decision"] = {"target_count": len(decision.target_ids), "external_count": len(decision.external_ids),
                              "unknown_count": len(decision.unknown_ids), "conflict_count": len(decision.conflict_ids),
                              "candidate_count": len(candidate_ids), "undecided_count": len(undecided),
                              "undecided_fraction": len(undecided) / len(candidate_ids) if len(candidate_ids) else None,
                              "reobserve_count": len(decision.reobserve)}
    return result


def _binary_mask(values, name):
    values = np.asarray(values)
    if values.ndim != 2 or values.dtype.kind not in "biuf" or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} must be a two-dimensional boolean or 0/1 mask")
    return values.astype(bool, copy=False)


def evaluate_mapped_membership(before, after, truth_mask, known, point_indices):
    """Score full reference vertices through a frozen geometry-only mapping.

    A known target vertex without a Gaussian match remains a false negative.
    Repeated mapped Gaussian IDs represent distinct reference vertices and must
    not be deduplicated. The original-ID changes are reported separately.
    """
    before, after = ids(before), ids(after)
    truth, valid, mapping = map(np.asarray, (truth_mask, known, point_indices))
    if (truth.ndim != 1 or valid.shape != truth.shape or mapping.shape != truth.shape
            or not np.isin(truth, [0, 1]).all() or not np.isin(valid, [0, 1]).all()
            or mapping.dtype.kind not in "iu" or np.any(mapping < -1)):
        raise ValueError("mapped membership requires aligned binary truth/known and integer mapping >= -1")
    truth, valid = truth.astype(bool), valid.astype(bool)
    def score(members):
        predicted = (mapping >= 0) & np.isin(mapping, members)
        tp = int((predicted & truth & valid).sum())
        fp = int((predicted & ~truth & valid).sum())
        fn = int((~predicted & truth & valid).sum())
        return {"tp": tp, "fp": fp, "fn": fn,
                "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "member_count": len(members), "reference_predicted_count": int((predicted & valid).sum())}
    first, last = score(before), score(after)
    return {"protocol": "full_reference_vertices_geometry_only_mapping", "before": first, "after": last,
            "delta_iou": last["iou"] - first["iou"] if first["iou"] is not None and last["iou"] is not None else None,
            "known_count": int(valid.sum()), "truth_known_count": int((truth & valid).sum()),
            "unmapped_known_count": int(((mapping < 0) & valid).sum()),
            "unmapped_target_count": int(((mapping < 0) & truth & valid).sum()),
            "added_count": len(np.setdiff1d(after, before)), "removed_count": len(np.setdiff1d(before, after))}


def pixel_metrics(prediction_mask, truth_mask, known):
    """Binary 2D metrics restricted to the explicit known-pixel domain.

    Unknown label, uncertain boundary and occlusion pixels must be False in
    ``known``. No resizing or thresholding is performed inside the evaluator.
    """
    predicted, truth, valid = [_binary_mask(value, name) for value, name in
        ((prediction_mask, "prediction_mask"), (truth_mask, "truth_mask"), (known, "known"))]
    if predicted.shape != truth.shape or valid.shape != truth.shape:
        raise ValueError("prediction, truth and known masks must use identical pixel coordinates")
    tp = int(np.count_nonzero(valid & predicted & truth))
    fp = int(np.count_nonzero(valid & predicted & ~truth))
    fn = int(np.count_nonzero(valid & ~predicted & truth))
    tn = int(np.count_nonzero(valid & ~predicted & ~truth))
    return {"protocol": "known_pixel_binary_2d", "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "known_pixels": int(valid.sum()), "unknown_pixels": int((~valid).sum()),
            "prediction_unknown_pixels": int(np.count_nonzero(predicted & ~valid)),
            "truth_known_pixels": int(np.count_nonzero(truth & valid))}


def evaluate_scene_instances(payload, truth_instance_ids, *, known=None, truth_instance_classes=None,
                             scene_id="", physical_scene_id="", point_indices=None,
                             class_name_to_id=None, iou_thresholds=(.25, .5)):
    """Adapt frozen scene export to the existing one-to-one 3D evaluator.

    Export: -1 background and 0..K-1 instances. Truth: -1 ignore, 0 background,
    1..J instances, or an existing ``SceneTargets``. If domains differ,
    ``point_indices[v]`` explicitly maps reference vertex v to its original
    Gaussian row; -1 means unmapped and predicts background. Unknown semantic
    classes remain geometric instances. These are diagnostics, not official AP.
    """
    import torch
    from ..prediction_contract import validate_prediction_contract
    from ..joint_instance.evaluation import FrozenPredictions, evaluate_predictions
    from ..joint_instance.types import SceneTargets

    labels = np.asarray(payload["point_labels"])
    validate_prediction_contract(labels, payload["instances"])
    declared_scene = payload.get("scene_id")
    if scene_id and declared_scene and declared_scene != scene_id:
        raise ValueError("scene export belongs to a different scene")
    scene_id = scene_id or declared_scene or ""
    if isinstance(truth_instance_ids, SceneTargets):
        if truth_instance_classes is not None:
            raise ValueError("SceneTargets already supplies instance classes")
        truth = truth_instance_ids.instance_ids.detach().cpu().numpy().copy()
        truth_classes = truth_instance_ids.instance_classes.detach().cpu().numpy().copy()
    else:
        truth = np.asarray(truth_instance_ids)
        if truth.ndim != 1 or truth.dtype.kind not in "iu" or np.any(truth < -1):
            raise ValueError("truth IDs must use a one-dimensional -1 ignore / 0 background / 1..J domain")
        truth = truth.astype(np.int64, copy=True)
        count = int(truth.max()) if len(truth) and truth.max() > 0 else 0
        truth_classes = (np.full(count, -1, np.int64) if truth_instance_classes is None
                         else np.asarray(truth_instance_classes))
    if (truth_classes.ndim != 1 or truth_classes.dtype.kind not in "iu" or
            np.any(truth_classes < -1) or (len(truth) and truth.max() > len(truth_classes))):
        raise ValueError("truth classes must align with positive instance IDs; -1 denotes unknown")
    if known is not None:
        valid = np.asarray(known)
        if valid.shape != truth.shape or not np.isin(valid, [0, 1]).all():
            raise ValueError("known scene points must be a boolean/0-1 mask aligned with truth")
        truth[~valid.astype(bool)] = -1
    if point_indices is not None:
        mapping = np.asarray(point_indices)
        if (mapping.shape != truth.shape or mapping.dtype.kind not in "iu" or
                np.any(mapping < -1) or np.any(mapping >= len(labels))):
            raise ValueError("point_indices must map every reference vertex to an original Gaussian row or -1")
        projected = np.full(len(mapping), -1, np.int64)
        represented = mapping >= 0
        projected[represented] = labels[mapping[represented]]
        labels = projected
    elif labels.shape != truth.shape:
        raise ValueError("different evaluation domains require an explicit point_indices mapping")
    count = len(payload["instances"])
    classes, scores, identities = [], [], []
    lookup = class_name_to_id or {}
    for numeric in range(count):
        meta = payload["instances"].get(str(numeric), payload["instances"].get(numeric))
        value = lookup.get(meta["class"], -1)
        if not isinstance(value, (int, np.integer)) or value < -1:
            raise ValueError("class_name_to_id values must be nonnegative IDs or -1 unknown")
        classes.append(value)
        scores.append(meta["score"])
        identities.append({"prediction_id": numeric + 1, "export_id": numeric,
                           "object_uid": meta.get("object_uid"), "class": meta["class"]})
    frozen = FrozenPredictions(torch.as_tensor(labels + 1, dtype=torch.long),
        torch.tensor(classes, dtype=torch.long), torch.tensor(scores, dtype=torch.float32),
        scene_id, physical_scene_id or scene_id)
    targets = SceneTargets(torch.as_tensor(truth, dtype=torch.long), torch.as_tensor(truth_classes, dtype=torch.long))
    report = evaluate_predictions(frozen, targets, iou_thresholds=iou_thresholds)
    report["prediction_identities"] = identities
    report["evaluation_scope"] = "full_scene_instances"
    report["source_point_count"] = len(payload["point_labels"])
    report["explicit_reference_mapping"] = point_indices is not None
    return report


def evaluate_paired_scene_instances(initial_payload, updated_payload, truth_instance_ids, *,
                                    iou_threshold=.5, **kwargs):
    """Pair scene diagnostics with the repository's existing maximum-TP protocol."""
    from ..joint_instance.evaluation import pair_evaluation_reports
    if len(initial_payload["point_labels"]) != len(updated_payload["point_labels"]):
        raise ValueError("paired scene exports must preserve the original Gaussian domain")
    if "iou_thresholds" in kwargs:
        raise ValueError("paired comparison takes a single iou_threshold")
    before = evaluate_scene_instances(initial_payload, truth_instance_ids,
                                       iou_thresholds=(iou_threshold,), **kwargs)
    after = evaluate_scene_instances(updated_payload, truth_instance_ids,
                                      iou_thresholds=(iou_threshold,), **kwargs)
    return pair_evaluation_reports(before, after, iou_threshold=iou_threshold)


def visualization_payload(graph, target, decision=None, match=None, *, truth_target=None, known_ids=None):
    """JSON-ready sidecar for common-scale before/after and correspondence plots."""
    if graph.target_uid != target.target_uid:
        raise ValueError("visualization target and graph identities must agree")
    before = np.isin(graph.original_ids, target.initial_g2_ids)
    after_ids = target.initial_g2_ids if decision is None else apply_local_decision(target, decision)
    after = np.isin(graph.original_ids, after_ids)
    state = np.full(len(graph.original_ids), "candidate", dtype=object)
    state[before & after] = "retained"
    state[~before & after] = "added"
    state[before & ~after] = "removed"
    if decision is not None:
        state[np.isin(graph.original_ids, decision.unknown_ids)] = "unknown"
        state[np.isin(graph.original_ids, np.union1d(decision.conflict_ids,
                                                   np.intersect1d(decision.target_ids, decision.external_ids)))] = "conflict"
    output = {"target_uid": target.target_uid, "scope_node": target.scope_node,
              "original_ids": graph.original_ids.tolist(), "xyz": graph.xyz.tolist(),
              "point_regions": graph.point_regions.tolist(), "initial_g2": before.tolist(),
              "final_membership": after.tolist(), "change_state": state.tolist(),
              "region_names": graph.region_names, "normalization": graph.normalization,
              "evidence_refs": graph.evidence_refs, "geometry_frozen": True}
    if match is not None:
        if match.target_uid != target.target_uid or len(match.owners) != graph.region_count:
            raise ValueError("visualization match must align with regions")
        output.update(region_owners=match.owners, matched_parts=match.matched_parts,
                      reference_uid=match.reference_uid, pose=match.pose)
    if (truth_target is None) != (known_ids is None):
        raise ValueError("review truth requires both target IDs and a known-label domain")
    if truth_target is not None:
        known = np.isin(graph.original_ids, ids(known_ids))
        truth = np.isin(graph.original_ids, ids(truth_target))
        output["evaluation_truth"] = np.where(known, truth.astype(int), -1).tolist()
    return output


__all__ = ["evaluate_membership", "evaluate_mapped_membership", "pixel_metrics", "evaluate_scene_instances",
           "evaluate_paired_scene_instances", "visualization_payload"]
