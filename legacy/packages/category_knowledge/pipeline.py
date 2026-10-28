"""Fixed-input object comparison followed by optional scene ownership export."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import numpy as np

from .types import MembershipDecision
from .io import save_bundle, write_json
from .retrieval import retrieve_references
from .integration import match_to_decision, apply_local_decision, apply_membership_decisions


def infer_object(target, regions, bank, model, *, mode="structure", top_k=3, time_limit=10.,
                 pose_hypotheses=None, excluded_object_ids=(), change_weight=.1):
    from .model import build_costs
    from .solver import solve_match, preserve_result
    if target.target_uid != regions.target_uid:
        raise ValueError("region graph belongs to a different target")
    if not np.isin(target.initial_g2_ids, regions.original_ids).all():
        raise ValueError("candidate domain must contain every original G2 member")
    if set(target.excluded_camera_ids) & {r.get("camera_uid") for r in regions.evidence_refs}:
        raise ValueError("evaluation view leaked into construction")
    if mode not in {"generic", "node", "structure"}:
        raise ValueError("unknown inference mode")
    references = [] if mode == "generic" else retrieve_references(
        target, regions, bank, top_k=top_k, excluded_object_ids=excluded_object_ids)
    if mode != "generic" and not references:
        match = preserve_result(regions, "no_compatible_reference", requested_mode=mode,
                                retrieved_references=[], prototype_missing=True, alternatives=[])
        decision = match_to_decision(target, regions, match)
        return {"match": match, "decision": decision, "members": apply_local_decision(target, decision)}
    poses = list(pose_hypotheses or [{"status": "unknown"}])
    if not any(p.get("status") == "unknown" for p in poses):
        poses.append({"status": "unknown"})
    alternatives = []
    for reference in references or [None]:
        for pose in poses if reference is not None else [{"status": "unknown"}]:
            costs = build_costs(model, regions, reference, pose=pose, top_k=top_k)
            result = solve_match(regions, reference, costs, mode=mode, top_k=top_k,
                                 time_limit=time_limit, identity_anchor_ids=target.identity_anchor_ids,
                                 pose=pose, change_weight=change_weight)
            alternatives.append(result)
    feasible = [r for r in alternatives if r.energy is not None]
    match = min(feasible, key=lambda r: r.energy) if feasible else alternatives[0]
    tied = [r for r in feasible if abs(r.energy - match.energy) <= 1e-6]
    disagreement = [i for i in range(regions.region_count)
                    if len({r.owners[i] for r in tied}) > 1]
    match = replace(match, diagnostics={**match.diagnostics, "requested_mode": mode,
        "retrieved_references": [r.uid for r in references], "prototype_missing": not references,
        "conflict_regions": disagreement,
        "alternatives": [{"reference_uid": r.reference_uid, "pose": r.pose,
                          "energy": r.energy, "status": r.status} for r in alternatives]})
    decision = match_to_decision(target, regions, match)
    return {"match": match, "decision": decision, "members": apply_local_decision(target, decision)}


def run_comparison(target, regions, bank, model, output, *, modes=("generic", "node", "structure"), **kwargs):
    """Every mode consumes the same saved candidate graph and immutable G2."""
    output = Path(output)
    save_bundle(target, output / "target")
    save_bundle(regions, output / "regions")
    np.savez_compressed(output / "g2.npz", original_ids=target.initial_g2_ids)
    results = {}
    for mode in modes:
        result = infer_object(target, regions, bank, model, mode=mode, **kwargs)
        dest = output / mode
        save_bundle(result["match"], dest / "match")
        save_bundle(result["decision"], dest / "decision")
        np.savez_compressed(dest / "members.npz", original_ids=result["members"])
        results[mode] = result
    write_json(output / "comparison.json", {
        "target_uid": target.target_uid, "scope": target.scope_node, "setting": "fixed_observations",
        "initial_count": len(target.initial_g2_ids), "candidate_count": len(regions.original_ids),
        "modes": {mode: {"member_count": len(row["members"]),
                         "added": len(np.setdiff1d(row["members"], target.initial_g2_ids)),
                         "removed": len(np.setdiff1d(target.initial_g2_ids, row["members"])),
                         "status": row["match"].status, "reference_uid": row["match"].reference_uid}
                  for mode, row in results.items()},
        "geometry_frozen": True, "research_effectiveness": "requires_labeled_comparison"})
    return results


def infer_with_reobservation(target, regions, bank, model, *, camera_candidates,
                            observe_and_rebuild, **kwargs):
    """Exactly one new camera and one local SAM refinement at most.

    Callback receives the concrete request and returns a new RegionGraph with
    newly measured camera evidence. It may expand candidates, never drop G2.
    The saved fixed-observation result is returned separately.
    """
    from .observations import choose_reobservation
    fixed = infer_object(target, regions, bank, model, **kwargs)
    request = choose_reobservation(target, regions, fixed["match"], camera_candidates)
    if request is None:
        return {"fixed": fixed, "reobserved": fixed, "request": None, "regions": regions}
    updated = observe_and_rebuild(request)
    old = {r["camera_uid"] for r in regions.evidence_refs}
    new = {r["camera_uid"] for r in updated.evidence_refs}
    if new - old != {request["camera_uid"]} or not old <= new:
        raise ValueError("reobservation must preserve old views and add exactly the selected camera")
    if int(updated.metadata.get("local_refinement_count", 0)) > 1:
        raise ValueError("at most one local refinement is allowed")
    return {"fixed": fixed, "reobserved": infer_object(target, updated, bank, model, **kwargs),
            "request": request, "regions": updated}


def export_scene_comparison(baseline, targets, decisions_by_mode, output, *, scene_id):
    """Assemble all modes from one G2 scene snapshot, then write once per mode."""
    from .integration import build_g2_initial_snapshot
    initial = build_g2_initial_snapshot(baseline, targets, scene_id=scene_id)
    output = Path(output)
    write_json(output / "g2-scene.json", initial)
    result = {}
    for mode, decisions in decisions_by_mode.items():
        value = apply_membership_decisions(initial["payload"], targets, decisions,
                                           scene_id=scene_id, baseline_is_g2=True)
        write_json(output / f"{mode}-scene.json", value)
        result[mode] = value
    return result
