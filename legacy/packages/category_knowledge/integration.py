"""Translate structural ownership into local deltas and one scene export."""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from ..category_relations import apply_scene_deltas, membership_delta
from ..prediction_contract import normalize_prediction, normalize_score
from .types import MembershipDecision, ids


def _scene(targets, scene_id):
    scenes = {target.scene_id for target in targets}
    if len(scenes) > 1 or (scene_id is not None and scenes and scenes != {scene_id}):
        raise ValueError("all targets must belong to the exported scene")
    result = scene_id or next(iter(scenes), None)
    if not result:
        raise ValueError("scene_id is required when no targets are supplied")
    if len({target.target_uid for target in targets}) != len(targets):
        raise ValueError("target UIDs must be unique")
    return result


def _owner(target):
    # Explicit identity can connect a part to its whole. Scope names and class
    # similarity never infer this connection.
    return target.physical_owner_uid or target.target_uid


def _validate_decision(target, decision):
    if decision.target_uid != target.target_uid or decision.scope_node != target.scope_node:
        raise ValueError("membership decision must match target identity and requested scope")


def _confirmed(decision):
    # Unknown and contradictory IDs abstain, keeping prior local membership.
    overlap = np.intersect1d(decision.target_ids, decision.external_ids)
    blocked = np.union1d(np.union1d(decision.unknown_ids, decision.conflict_ids), overlap)
    return np.setdiff1d(decision.target_ids, blocked), np.setdiff1d(decision.external_ids, blocked)


def match_to_decision(target, graph, match):
    """A saved fixed-observation match can change T/E without another SAM call."""
    if graph.target_uid != target.target_uid or match.target_uid != target.target_uid:
        raise ValueError("target, region graph and match identities must agree")
    if len(match.owners) != graph.region_count:
        raise ValueError("match owners must align with every region")
    labels = np.asarray(match.owners, dtype=str)[graph.point_regions]
    conflicts = ids(match.diagnostics.get("conflict_ids", ()))
    conflict_regions = ids(match.diagnostics.get("conflict_regions", ()))
    if len(conflict_regions) and conflict_regions[-1] >= graph.region_count:
        raise ValueError("conflict region outside query graph")
    conflicts = np.union1d(conflicts, graph.original_ids[np.isin(graph.point_regions, conflict_regions)])
    if not np.isin(conflicts, graph.original_ids).all():
        raise ValueError("conflict Gaussian outside query graph")
    return MembershipDecision(target.target_uid, target.scope_node,
        target_ids=graph.original_ids[labels == "target"],
        external_ids=graph.original_ids[labels == "external"],
        unknown_ids=graph.original_ids[labels == "unknown"], conflict_ids=conflicts,
        reobserve=list(match.diagnostics.get("reobserve", ())),
        evidence_refs=list(graph.evidence_refs) + list(match.evidence_refs),
        metadata={"reference_uid": match.reference_uid, "match_status": match.status,
                  "energy": match.energy, "pose": dict(match.pose),
                  "decision_source": "joint_structure_fixed_observations",
                  "scope_kind": target.scope_kind, "physical_owner_uid": target.physical_owner_uid})


def apply_local_decision(target, decision):
    """Apply add/delete relative to immutable G2; unknown old members survive."""
    _validate_decision(target, decision)
    confirmed_target, confirmed_external = _confirmed(decision)
    confirmed_external = np.setdiff1d(confirmed_external, target.identity_anchor_ids)
    return membership_delta(target.initial_g2_ids, confirmed_target, confirmed_external)


def _parse_baseline(baseline, scene_id):
    raw = np.asarray(baseline["point_labels"])
    if raw.ndim != 1 or raw.dtype.kind not in "iu" or np.any(raw < -1):
        raise ValueError("baseline needs one integer label >= -1 per original Gaussian")
    labels = raw.astype(np.int64, copy=True)
    metadata, by_uid = {}, {}
    for key, source in baseline["instances"].items():
        numeric = int(key)
        if numeric < 0 or numeric in metadata:
            raise ValueError("baseline instance IDs must be unique and nonnegative")
        meta = dict(source)
        uid = meta.get("object_uid") or f"{scene_id}:B0:{numeric:06d}"
        if uid in by_uid:
            raise ValueError("baseline object UIDs must be unique")
        if not isinstance(meta.get("class"), str) or not meta["class"]:
            raise ValueError("baseline instance class must be nonempty")
        normalize_score(meta.get("score"))
        meta["object_uid"] = uid
        metadata[numeric], by_uid[uid] = meta, numeric
    if set(np.unique(labels[labels >= 0])) != set(metadata):
        raise ValueError("baseline labels and instance metadata must agree")
    return labels, metadata, by_uid


def build_g2_initial_snapshot(baseline, targets, *, scene_id=None):
    """Replace whole owners with G2, retain immutable B0 at identity conflicts.

    Claims sharing an explicitly supplied physical owner are one identity. A
    scoped part with such an owner preserves the owner's other B0/G2 members;
    without it the part remains a distinct scoped target.
    """
    targets = list(targets)
    scene_id = _scene(targets, scene_id)
    original, metadata, by_uid = _parse_baseline(baseline, scene_id)
    labels = original.copy()
    claims = defaultdict(list)
    next_id = max(metadata, default=-1) + 1
    for target in sorted(targets, key=lambda item: item.target_uid):
        owner = _owner(target)
        members = target.initial_g2_ids
        if len(members) and members[-1] >= len(labels):
            raise ValueError("G2 member outside the frozen Gaussian domain")
        if owner not in by_uid:
            by_uid[owner] = next_id
            metadata[next_id] = {"object_uid": owner, "class": "unknown", "score": 0.0}
            next_id += 1
        meta = metadata[by_uid[owner]]
        meta["source_uids"] = sorted(set(meta.get("source_uids", ())) | {target.target_uid})
        meta["scopes"] = sorted(set(meta.get("scopes", ())) | {target.scope_node})
        claims[owner].append(members)
    point_claims = np.zeros(len(labels), dtype=np.int32)
    sole_owner = np.full(len(labels), -1, dtype=np.int64)
    for owner, rows in sorted(claims.items()):
        members = np.unique(np.concatenate(rows))
        point_claims[members] += 1
        sole_owner[members] = by_uid[owner]
    whole_owners = {_owner(target) for target in targets if target.scope_kind == "whole"}
    replaced = np.isin(original, [by_uid[owner] for owner in whole_owners])
    labels[replaced] = -1
    unique = point_claims == 1
    labels[unique] = sole_owner[unique]
    # A scoped part preserves its owner's other members. Multiple independent
    # claims keep the original owner, including original -1, in every method.
    labels[point_claims > 1] = original[point_claims > 1]
    for numeric, meta in metadata.items():
        meta["point_count"] = int(np.count_nonzero(labels == numeric))
    normalized = normalize_prediction(labels, metadata)
    payload = {"point_labels": normalized.point_labels.tolist(), "instances": normalized.instances,
               "prediction_contract": normalized.audit, "repair_policy": "category-knowledge-initial-g2"}
    return {"payload": payload,
            "target_owner_uids": {target.target_uid: _owner(target) for target in targets},
            "summary": {"target_count": len(targets), "g2_single_claim_count": int(unique.sum()),
                        "g2_conflict_count": int(np.count_nonzero(point_claims > 1)),
                        "replaced_whole_owner_count": len(whole_owners),
                        "removed_non_g2_legacy_members": int(np.count_nonzero(replaced & (point_claims == 0))),
                        "changed_gaussian_count": int(np.count_nonzero(labels != original))}}


def apply_membership_decisions(baseline, targets, decisions, *, scene_id=None, baseline_is_g2=False):
    """Export once, after every target has independently matched the same input.

    Existing ownership competes with an incoming claim. Explicit release permits
    transfer; cross-identity competition retains the initial scene owner. Part
    scopes update their explicit whole owner locally rather than replacing it.
    """
    targets = list(targets)
    decisions = list(decisions)
    scene_id = _scene(targets, scene_id)
    by_target = {target.target_uid: target for target in targets}
    if len({decision.target_uid for decision in decisions}) != len(decisions):
        raise ValueError("supply one consolidated decision per target")
    initial = ({"payload": baseline, "summary": {},
                "target_owner_uids": {t.target_uid: _owner(t) for t in targets}}
               if baseline_is_g2 else build_g2_initial_snapshot(baseline, targets, scene_id=scene_id))
    point_count = len(initial["payload"]["point_labels"])
    proposals, local = [], {}
    for decision in decisions:
        if decision.target_uid not in by_target:
            raise ValueError("decision references an unknown target")
        target = by_target[decision.target_uid]
        _validate_decision(target, decision)
        for name in ("target_ids", "external_ids", "unknown_ids", "conflict_ids"):
            values = getattr(decision, name)
            if len(values) and values[-1] >= point_count:
                raise ValueError("decision ID outside the frozen Gaussian domain")
        positive, negative = _confirmed(decision)
        negative = np.setdiff1d(negative, target.identity_anchor_ids)
        if target.scope_kind == "part" and target.physical_owner_uid:
            # External to a lampshade can still be internal to its whole lamp.
            # Only release prior members of this requested part scope.
            negative = np.intersect1d(negative, target.initial_g2_ids)
        proposal = {"uid": _owner(target), "confirmed_target": positive,
                    "confirmed_external": negative, "source_uids": [target.target_uid]}
        # Semantic metadata is optional and never gates geometric membership.
        if "class" in decision.metadata:
            proposal["class"] = decision.metadata["class"]
            proposal["score"] = decision.metadata.get("score", 0.)
        proposals.append(proposal)
        after = apply_local_decision(target, decision)
        local[target.target_uid] = {"initial_g2_ids": target.initial_g2_ids.tolist(),
            "members": after.tolist(), "added_ids": np.setdiff1d(after, target.initial_g2_ids).tolist(),
            "removed_ids": np.setdiff1d(target.initial_g2_ids, after).tolist(),
            "scope_node": target.scope_node, "scope_kind": target.scope_kind,
            "physical_owner_uid": _owner(target)}
    result = apply_scene_deltas(initial["payload"], proposals, scene_id=scene_id)
    result["payload"]["repair_policy"] = "category-knowledge-structural-delta"
    result["initial_snapshot"] = initial
    result["local_results"] = local
    result["summary"]["local_target_count"] = len(local)
    return result


__all__ = ["match_to_decision", "apply_local_decision", "build_g2_initial_snapshot", "apply_membership_decisions"]
