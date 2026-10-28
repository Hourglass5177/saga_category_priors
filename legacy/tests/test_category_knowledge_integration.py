import json
import numpy as np
import pytest

from category_priors.category_knowledge.evaluation import evaluate_membership, visualization_payload
from category_priors.category_knowledge.integration import (
    apply_local_decision, apply_membership_decisions, build_g2_initial_snapshot, match_to_decision,
)
from category_priors.category_knowledge.types import MembershipDecision, MatchResult, RegionGraph, TargetState
from category_priors.prediction_contract import validate_prediction_contract


def target(uid="a", members=(0, 1, 2), **kwargs):
    return TargetState(uid, "s", "body", np.asarray(members, np.int64), **kwargs)


def baseline():
    return {"point_labels": [0, 0, 0, 0, 1, 1, -1, -1, -1], "instances": {
        "0": {"class": "lamp", "score": .8, "object_uid": "whole"},
        "1": {"class": "table", "score": .7, "object_uid": "table"}}}


def owner_ids(payload, uid):
    raw = next((int(key) for key, meta in payload["instances"].items() if meta["object_uid"] == uid), None)
    return [] if raw is None else np.flatnonzero(np.asarray(payload["point_labels"]) == raw).tolist()


def graph():
    return RegionGraph("a", np.array([7, 0, 2]), np.array([[7, 0, 0], [0, 0, 0], [2, 0, 0]]),
        np.ones((3, 448)), np.array([0, 1, 2]), np.ones((3, 448)), np.zeros((3, 12)), np.zeros((3, 8)))


def test_structural_match_directly_adds_and_deletes_while_unknown_preserves_g2():
    t, g = target(), graph()
    match = MatchResult("a", ["target", "unknown", "external"], [0, None, None],
                        reference_uid="reference", status="complete")
    decision = match_to_decision(t, g, match)
    assert apply_local_decision(t, decision).tolist() == [0, 1, 7]
    assert decision.target_ids.tolist() == [7] and decision.external_ids.tolist() == [2]
    assert t.initial_g2_ids.tolist() == [0, 1, 2]
    sidecar = visualization_payload(g, t, decision, match)
    assert sidecar["original_ids"] == [7, 0, 2]
    assert sidecar["change_state"] == ["added", "unknown", "removed"]
    assert sidecar["xyz"] == g.xyz.tolist()
    json.dumps(sidecar, allow_nan=False)


def test_unknown_conflicts_and_rejected_identity_do_not_change_membership():
    t = target()
    d = MembershipDecision("a", "body", target_ids=[4, 5, 6], external_ids=[0, 1, 4],
                           unknown_ids=[0, 5], conflict_ids=[1, 6])
    assert apply_local_decision(t, d).tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="identity"):
        apply_local_decision(t, MembershipDecision("other", "body"))


def test_anchor_protection_is_per_gaussian_and_never_adds_the_rest_of_its_region():
    t = target(identity_anchor_ids=np.array([0, 7]))
    g = graph()
    matched = MatchResult("a", ["external", "external", "external"], [None, None, None])
    decision = match_to_decision(t, g, matched)
    assert apply_local_decision(t, decision).tolist() == [0, 1]
    output = apply_membership_decisions(baseline(), [t], [decision])
    assert owner_ids(output["payload"], "a") == [0, 1]


def test_initial_snapshot_uses_g2_and_preserves_b0_at_conflicts_and_elsewhere():
    b = baseline()
    old = json.dumps(b, sort_keys=True)
    first, second = target("a", [0, 6, 7]), target("b", [4, 6, 7])
    initial = build_g2_initial_snapshot(b, [first, second])
    assert owner_ids(initial["payload"], "a") == [0]
    assert owner_ids(initial["payload"], "b") == [4]
    assert owner_ids(initial["payload"], "whole") == [1, 2, 3]
    assert initial["payload"]["point_labels"][6:8] == [-1, -1]
    assert initial["summary"]["g2_conflict_count"] == 2
    assert json.dumps(b, sort_keys=True) == old
    reverse = build_g2_initial_snapshot(b, [second, first])
    assert reverse == initial


def test_scene_export_releases_explicit_external_and_retains_cross_instance_conflicts():
    a, b = target("a", [0, 1, 2]), target("b", [4, 5])
    da = MembershipDecision("a", "body", target_ids=[4, 6, 8], external_ids=[1, 2])
    db = MembershipDecision("b", "body", target_ids=[1, 6], external_ids=[5])
    result = apply_membership_decisions(baseline(), [a, b], [da, db])
    payload = result["payload"]
    assert owner_ids(payload, "a") == [0, 8]  # 4 belongs to b; both contest unassigned 6
    assert owner_ids(payload, "b") == [1, 4]
    assert owner_ids(payload, "whole") == [3]
    assert result["summary"]["contested_point_count"] == 2
    assert payload["point_labels"][2] == -1 and payload["point_labels"][6] == -1
    validate_prediction_contract(np.array(payload["point_labels"]), payload["instances"])
    json.dumps(result, allow_nan=False)
    reversed_result = apply_membership_decisions(baseline(), [b, a], [db, da])
    assert reversed_result["payload"] == payload


def test_part_scope_updates_whole_without_deleting_other_whole_parts():
    part = target("shade", [0, 1], scope_kind="part", physical_owner_uid="whole")
    decision = MembershipDecision("shade", "body", target_ids=[7], external_ids=[1, 2, 3])
    result = apply_membership_decisions(baseline(), [part], [decision])
    assert owner_ids(result["payload"], "whole") == [0, 2, 3, 7]
    assert owner_ids(result["payload"], "shade") == []
    assert result["local_results"]["shade"]["members"] == [0, 7]
    # With no explicit identity bridge, the same scope is its own instance.
    standalone = target("shade", [0, 1], scope_kind="part")
    separate = apply_membership_decisions(baseline(), [standalone], [decision])
    assert owner_ids(separate["payload"], "whole") == [2, 3]
    assert owner_ids(separate["payload"], "shade") == [0, 7]


def test_g2_aliases_share_explicit_owner_and_missing_decision_preserves_initial():
    first = target("a", [0, 6], physical_owner_uid="same")
    second = target("b", [1, 6], physical_owner_uid="same")
    initial = build_g2_initial_snapshot(baseline(), [first, second])
    assert initial["summary"]["g2_conflict_count"] == 0
    assert owner_ids(initial["payload"], "same") == [0, 1, 6]
    output = apply_membership_decisions(initial["payload"], [first, second], [], baseline_is_g2=True)
    assert output["payload"]["point_labels"] == initial["payload"]["point_labels"]


def test_same_whole_owner_cannot_keep_legacy_members_outside_g2():
    original = baseline()
    whole = target("whole-query", [0, 6], physical_owner_uid="whole")
    initial = build_g2_initial_snapshot(original, [whole])
    assert owner_ids(initial["payload"], "whole") == [0, 6]
    assert owner_ids(initial["payload"], "table") == [4, 5]
    assert initial["summary"]["removed_non_g2_legacy_members"] == 3
    unchanged = apply_membership_decisions(original, [whole], [])
    assert owner_ids(unchanged["payload"], "whole") == [0, 6]
    # Part scopes still preserve other parts of the explicitly linked owner.
    part = target("shade", [0, 6], scope_kind="part", physical_owner_uid="whole")
    assert owner_ids(build_g2_initial_snapshot(original, [part])["payload"], "whole") == [0, 1, 2, 3, 6]


def test_evaluation_excludes_unknown_truth_and_reports_wrong_additions_and_deletions():
    report = evaluate_membership([0, 1, 7], [0, 2, 5, 7], [0, 1, 2], [0, 1, 2, 3, 5])
    assert report["before"]["iou"] == 2 / 3
    assert report["after"]["iou"] == 2 / 4
    assert report["added_true"] == report["added_false"] == report["removed_true"] == 1
    assert report["after"]["unknown_member_count"] == 1
    assert evaluate_membership([], [], [], [1])["after"]["iou"] is None
    json.dumps(report, allow_nan=False)
