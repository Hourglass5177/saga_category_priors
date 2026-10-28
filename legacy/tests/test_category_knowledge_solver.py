from itertools import product

import numpy as np
import pytest

from category_priors.category_knowledge.solver import MatchCosts, PairTerm, solve_match
from category_priors.category_knowledge.types import KnowledgeGraph, RegionGraph, RelationEdge


def graphs(n=2, p=2):
    regions = RegionGraph("target", np.arange(n), np.zeros((n, 3)), np.zeros((n, 448)),
                          np.arange(n), np.zeros((n, 448)), np.zeros((n, 12)),
                          np.tile([.2, 0, 1, .5, 0, 1, 1, 0], (n, 1)),
                          edges=[RelationEdge(i, i + 1) for i in range(n - 1)])
    reference = KnowledgeGraph("ref", "new dynamic concept", "whole", [f"part {i}" for i in range(p)],
                               np.zeros((p, 448)), np.zeros((p, 12)))
    return regions, reference


def test_many_fragments_can_match_one_part():
    regions, reference = graphs(3, 1)
    costs = MatchCosts(np.tile([0, 5, 2], (3, 1)), -np.ones((3, 1)), np.zeros(3))
    result = solve_match(regions, reference, costs)
    assert result.status == "optimal"
    assert result.owners == ["target"] * 3
    assert result.matched_parts == [0, 0, 0]


def test_unmatched_target_abstains_but_generic_and_empty_reference_use_observations():
    regions, reference = graphs(1, 1)
    costs = MatchCosts(np.array([[0, 1, 2]]), np.array([[100]]), np.zeros(1))
    for mode in ("node", "structure"):
        result = solve_match(regions, reference, costs, mode=mode)
        assert result.owners == ["unknown"] and result.matched_parts == [None]
        assert result.diagnostics["target_acceptance"] == "requires_part_correspondence"
    generic = solve_match(regions, reference, costs, mode="generic")
    assert generic.owners == ["target"] and generic.matched_parts == [None]
    empty = solve_match(regions, None, costs)
    assert empty.owners == ["target"]
    assert empty.matched_parts == [None] and empty.reference_uid is None
    assert empty.diagnostics["mode"] == "generic"


def test_structure_changes_ownership_with_exactly_the_same_observations():
    regions, reference = graphs()
    observations = regions.observations.copy()
    costs = MatchCosts(np.tile([.6, 3, 0], (2, 1)), np.array([[.2, 3], [3, .2]]),
                       np.zeros(2), [PairTerm(0, 0, 1, 1, -2)])
    generic = solve_match(regions, reference, costs, mode="generic")
    node = solve_match(regions, reference, costs, mode="node")
    structure = solve_match(regions, reference, costs, mode="structure")
    assert generic.owners == node.owners == ["unknown", "unknown"]
    assert structure.owners == ["target", "target"]
    assert structure.matched_parts == [0, 1]
    np.testing.assert_array_equal(observations, regions.observations)


def test_incompatible_relation_can_reject_new_target_without_deleting_old_g2():
    from category_priors.category_knowledge.integration import match_to_decision, apply_local_decision
    from category_priors.category_knowledge.types import TargetState

    regions, reference = graphs(2, 1)
    original = regions.observations.copy()
    costs = MatchCosts(np.array([[0, 3, .4], [0, 3, .7]]),
                       np.full((2, 1), -.25), np.zeros(2), [PairTerm(0, 0, 1, 0, 2)])
    node = solve_match(regions, reference, costs, mode="node", change_weight=0)
    structure = solve_match(regions, reference, costs, mode="structure", change_weight=0)
    assert node.owners == ["target", "target"]
    assert structure.owners == ["unknown", "target"]
    assert structure.matched_parts == [None, 0]
    # Rejected additions stay out; exactly the same abstention keeps an old G2
    # member instead of interpreting lack of correspondence as external.
    for initial, expected in (([1], [1]), ([0], [0, 1])):
        target = TargetState("target", "scene", "whole", np.asarray(initial))
        decision = match_to_decision(target, regions, structure)
        assert apply_local_decision(target, decision).tolist() == expected
        assert decision.external_ids.size == 0
    np.testing.assert_array_equal(original, regions.observations)


def test_unmatched_mixed_region_keeps_only_its_original_g2_points():
    from category_priors.category_knowledge.integration import match_to_decision, apply_local_decision
    from category_priors.category_knowledge.types import TargetState

    regions = RegionGraph("target", np.array([0, 7]), np.zeros((2, 3)), np.ones((2, 448)),
                          np.array([0, 0]), np.ones((1, 448)), np.zeros((1, 12)),
                          np.array([[.2, 0, 1, .5, 0, 1, 1, 0]]))
    _, reference = graphs(1, 1)
    costs = MatchCosts(np.array([[0, 3, 2]]), np.array([[100]]), np.zeros(1))
    result = solve_match(regions, reference, costs)
    state = TargetState("target", "scene", "whole", np.array([0]))
    decision = match_to_decision(state, regions, result)
    assert result.owners == ["unknown"]
    assert decision.unknown_ids.tolist() == [0, 7]
    assert apply_local_decision(state, decision).tolist() == [0]


def test_external_requires_saved_external_evidence():
    regions, reference = graphs(1, 1)
    costs = MatchCosts(np.array([[3, -100, 0]]), np.ones((1, 1)), np.zeros(1))
    assert solve_match(regions, reference, costs).owners == ["unknown"]
    regions.observations[0, [1, 7]] = [.4, 1]
    assert solve_match(regions, reference, costs).owners == ["external"]
    anchored = solve_match(regions, reference, costs, identity_anchor_ids=[0])
    assert anchored.owners == ["external"]  # Anchor protection is point-level at write-back.
    assert anchored.diagnostics["anchor_regions"] == [0]


def test_signed_pair_linearization_matches_exhaustive_optimum():
    regions, reference = graphs()
    regions.observations[:, [1, 7]] = [.3, 1]
    costs = MatchCosts(np.array([[.5, .8, 0], [.2, .4, .3]]), np.array([[-.5, .1], [.4, -.2]]),
                       np.array([.1, .2]), [PairTerm(0, 0, 1, 1, -.9), PairTerm(0, 0, 1, 0, 2)])
    energies = []
    # owner 0=target, 1=external, 2=unknown; part -1=null.
    for owners in product(range(3), repeat=2):
        for parts in product(range(-1, 2), repeat=2):
            if any((j >= 0) != (owner == 0) for j, owner in zip(parts, owners)):
                continue
            value = sum(costs.owner[i, owners[i]] + (costs.null[i] if parts[i] < 0 else costs.node[i, parts[i]]) for i in range(2))
            value += sum(term.cost for term in costs.pair_terms if parts[term.region_i] == term.part_j and parts[term.region_k] == term.part_l)
            energies.append(value)
    result = solve_match(regions, reference, costs, change_weight=0)
    assert result.energy == pytest.approx(min(energies))


def test_equal_energy_prefers_unknown_and_geometry_alone_cannot_add():
    regions, reference = graphs(1, 1)
    costs = MatchCosts(np.zeros((1, 3)), np.zeros((1, 1)), np.zeros(1))
    result = solve_match(regions, reference, costs, change_weight=0)
    assert result.owners == ["unknown"] and result.matched_parts == [None]
    regions.observations[:] = 0
    costs.node[:] = -100
    assert solve_match(regions, reference, costs).owners == ["unknown"]


def test_global_change_cost_discourages_new_members_without_evidence_advantage():
    regions, reference = graphs(1, 1)
    regions.observations[0, 3] = 0
    costs = MatchCosts(np.array([[0, 3, .05]]), np.zeros((1, 1)), np.zeros(1))
    assert solve_match(regions, reference, costs, change_weight=0).owners == ["target"]
    assert solve_match(regions, reference, costs, change_weight=.1).owners == ["unknown"]


def test_solver_failure_preserves_baseline(monkeypatch):
    import scipy.optimize
    regions, reference = graphs(1, 1)
    costs = MatchCosts(np.zeros((1, 3)), np.zeros((1, 1)), np.zeros(1))
    def fail(*args, **kwargs):
        raise RuntimeError("simulated solver failure")
    monkeypatch.setattr(scipy.optimize, "milp", fail)
    result = solve_match(regions, reference, costs)
    assert result.status == "preserved"
    assert result.owners == ["unknown"] and result.matched_parts == [None]
