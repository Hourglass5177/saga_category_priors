"""Sparse local MILP: many-to-one correspondence coupled to target acceptance.

All-unknown/null is feasible. It preserves baseline membership at write-back.
There is no prototype-completeness constraint and no column uniqueness rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from time import perf_counter

import numpy as np

from .types import OWNER_NAMES, KnowledgeGraph, MatchResult, RegionGraph


@dataclass(frozen=True)
class PairTerm:
    region_i: int
    part_j: int
    region_k: int
    part_l: int
    cost: float


@dataclass
class MatchCosts:
    owner: np.ndarray
    node: np.ndarray
    null: np.ndarray
    pair_terms: list[PairTerm] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, regions: int, parts: int):
        for name, shape in (("owner", (regions, 3)), ("node", (regions, parts)), ("null", (regions,))):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite with shape {shape}")
            setattr(self, name, value)
        for term in self.pair_terms:
            if not (0 <= term.region_i < regions and 0 <= term.region_k < regions and term.region_i != term.region_k
                    and 0 <= term.part_j < parts and 0 <= term.part_l < parts and np.isfinite(term.cost)):
                raise ValueError("invalid pair energy term")


def preserve_result(regions: RegionGraph, reason: str, *, reference_uid=None, pose=None, **diagnostics):
    return MatchResult(target_uid=regions.target_uid, owners=["unknown"] * regions.region_count,
                       matched_parts=[None] * regions.region_count, reference_uid=reference_uid,
                       status="preserved", pose=pose or {"status": "unknown"},
                       evidence_refs=list(regions.evidence_refs),
                       diagnostics={"preserve_baseline": True, "reason": reason, **diagnostics})


def ownership_change_cost(observations, weight: float = .1):
    """One global cost for adding/removing old G2 membership; unknown is unchanged."""
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("change_weight must be finite/nonnegative")
    fraction = np.clip(np.asarray(observations)[:, 3], 0, 1)
    return weight * np.stack((1 - fraction, fraction, np.zeros_like(fraction)), axis=1)


def solve_match(regions: RegionGraph, reference: KnowledgeGraph | None, costs: MatchCosts | None,
                *, mode: str = "structure", top_k: int = 3, time_limit: float = 10.0,
                identity_anchor_ids=None, pose=None, change_weight: float = .1) -> MatchResult:
    """Jointly minimize ownership, correspondence/null and optional relation energy.

    ``generic`` uses ownership only; ``node`` adds correspondence; ``structure``
    also uses pair terms. With a reference, target acceptance requires a part
    correspondence; null abstains through unknown or supported external evidence.
    Unknown preserves original G2 at write-back, including true target parts
    absent from the selected reference. Generic ownership is unchanged.
    """
    if mode not in {"generic", "node", "structure"}:
        raise ValueError("mode must be generic, node or structure")
    if top_k < 1 or not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("top_k and time_limit must be positive")
    if costs is None:
        return preserve_result(regions, "no_costs", mode=mode)
    n = regions.region_count
    p = len(reference.part_names) if reference is not None else np.asarray(costs.node).shape[1]
    reference_uid = reference.uid if reference is not None else None
    requested_mode = mode
    if reference is None or not p:
        mode = "generic"
    if not n:
        return preserve_result(regions, "empty_regions", reference_uid=reference_uid, mode=mode)
    costs.validate(n, p)
    owner_costs = costs.owner + ownership_change_cost(regions.observations, change_weight)
    effective_pose = pose or costs.metadata.get("pose", {"status": "unknown"})
    # Variables: three one-hot owners, a null choice per region, sparse matches,
    # then binary products for retained pair terms. Every baseline point can
    # remain untouched through unknown, independent of its previous G2 label.
    owner_index = np.arange(3 * n).reshape(n, 3)
    null_index = np.arange(3 * n, 4 * n)
    objective = list(owner_costs.ravel()) + list(costs.null if mode != "generic" else np.zeros(n))
    lower = [0.0] * len(objective)
    upper = [1.0] * len(objective)
    match_index = {}
    candidates = [[] for _ in range(n)]
    if mode != "generic":
        for i in range(n):
            # Stable ordering matters for symmetric/repeated parts.
            candidates[i] = np.argsort(costs.node[i], kind="stable")[:min(top_k, p)].tolist()
            for j in candidates[i]:
                match_index[i, j] = len(objective)
                objective.append(float(costs.node[i, j]))
                lower.append(0.0)
                upper.append(1.0)
    anchor_regions = set()
    if identity_anchor_ids is not None:
        mask = np.isin(regions.original_ids, np.asarray(identity_anchor_ids, dtype=np.int64))
        anchor_regions = set(regions.point_regions[mask].tolist())
    external_allowed = (regions.observations[:, 7] > 0) & (regions.observations[:, 1] > 0)
    feature_present = regions.feature_valid & (np.linalg.norm(regions.region_features, axis=1) > 0)
    text_present = np.linalg.norm(regions.text_features, axis=1) > 0
    observation_present = np.any(regions.observations[:, [2, 6, 7]] > 0, axis=1)
    has_evidence = feature_present | text_present | observation_present
    for i in range(n):
        if not external_allowed[i]:
            upper[owner_index[i, 1]] = 0.0
        if not has_evidence[i]:
            upper[owner_index[i, 0]] = upper[owner_index[i, 1]] = 0.0
    rows, columns, values, row_lower, row_upper = [], [], [], [], []

    def constraint(entries, lo, hi):
        row = len(row_lower)
        for column, value in entries:
            rows.append(row)
            columns.append(int(column))
            values.append(float(value))
        row_lower.append(lo)
        row_upper.append(hi)

    for i in range(n):
        constraint([(x, 1) for x in owner_index[i]], 1, 1)
        matches = [(match_index[i, j], 1) for j in candidates[i]]
        constraint(matches + [(null_index[i], 1)], 1, 1)
        # In reference-conditioned modes, accepting a target must incur its
        # part and relation energies. Allowing target+null would let a cheap
        # owner unary bypass all structural evidence. A missing match abstains
        # through unknown; it is never enough evidence to delete old G2.
        constraint(matches + [(owner_index[i, 0], -1)],
                   0 if mode != "generic" else -np.inf, 0)
    retained_pairs = 0
    if mode == "structure":
        for term in costs.pair_terms:
            a = match_index.get((term.region_i, term.part_j))
            b = match_index.get((term.region_k, term.part_l))
            if a is None or b is None or term.cost == 0:
                continue
            z = len(objective)
            objective.append(float(term.cost))
            lower.append(0.0)
            upper.append(1.0)
            constraint([(z, 1), (a, -1)], -np.inf, 0)
            constraint([(z, 1), (b, -1)], -np.inf, 0)
            constraint([(z, 1), (a, -1), (b, -1)], -1, np.inf)
            retained_pairs += 1
    c = np.asarray(objective, np.float64)
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix, csr_matrix, vstack
        matrix = coo_matrix((values, (rows, columns)), shape=(len(row_lower), len(c))).tocsr()
        lb, ub = np.asarray(lower), np.asarray(upper)
        started = perf_counter()
        result = milp(c, integrality=np.ones(len(c), np.uint8),
                      bounds=Bounds(lb, ub),
                      constraints=LinearConstraint(matrix, row_lower, row_upper),
                      options={"time_limit": float(time_limit), "mip_rel_gap": 0.0, "disp": False})
        if result.x is None or not np.isfinite(result.x).all():
            return preserve_result(regions, "solver_no_feasible_solution", reference_uid=reference_uid,
                                   pose=effective_pose, mode=mode, solver_status=int(result.status))
        # HiGHS legitimately ignores tiny epsilon objectives. A second bounded
        # solve selects unknown/null among equal primary energies instead.
        primary_status, primary_message = int(result.status), str(result.message)
        primary_gap = getattr(result, "mip_gap", None)
        primary_bound = getattr(result, "mip_dual_bound", None)
        primary_gap = float(primary_gap) if primary_gap is not None and np.isfinite(primary_gap) else None
        primary_bound = float(primary_bound) if primary_bound is not None and np.isfinite(primary_bound) else None
        tie_refined = False
        remaining = time_limit - (perf_counter() - started)
        if primary_status == 0 and remaining > .05:
            optimum = float(c @ np.rint(result.x))
            tolerance = 1e-8 * max(1, abs(optimum))
            secondary = np.zeros_like(c)
            secondary[owner_index[:, :2].ravel()] = 1
            secondary[list(match_index.values())] = 1 / (n + 1)
            refinement = milp(secondary, integrality=np.ones(len(c), np.uint8), bounds=Bounds(lb, ub),
                              constraints=LinearConstraint(vstack((matrix, csr_matrix(c[None, :]))),
                                                           [*row_lower, -np.inf], [*row_upper, optimum + tolerance]),
                              options={"time_limit": remaining, "mip_rel_gap": 0.0, "disp": False})
            if (refinement.x is not None and np.isfinite(refinement.x).all()
                    and float(c @ np.rint(refinement.x)) <= optimum + tolerance):
                result = refinement
                tie_refined = True
        solution = np.rint(result.x)
        product = matrix @ solution
        if (np.max(np.abs(solution - result.x)) > 1e-5 or np.any(solution < lb - 1e-6)
                or np.any(solution > ub + 1e-6) or np.any(product < np.asarray(row_lower) - 1e-6)
                or np.any(product > np.asarray(row_upper) + 1e-6)):
            return preserve_result(regions, "solver_invalid_solution", reference_uid=reference_uid,
                                   pose=effective_pose, mode=mode)
        owners = [OWNER_NAMES[int(np.argmax(solution[row]))] for row in owner_index]
        parts = [next((j for j in candidates[i] if solution[match_index[i, j]] > .5), None) for i in range(n)]
        return MatchResult(target_uid=regions.target_uid, owners=owners, matched_parts=parts,
                           reference_uid=reference_uid, energy=float(c @ solution),
                           status="optimal" if primary_status == 0 else "feasible",
                           pose=effective_pose, evidence_refs=list(regions.evidence_refs),
                           diagnostics={"mode": mode, "requested_mode": requested_mode,
                                        "variables": len(c), "pair_variables": retained_pairs,
                                        "solver_status": primary_status, "solver_message": primary_message,
                                        "solver_mip_gap": primary_gap, "solver_dual_bound": primary_bound,
                                        "external_evidence_regions": np.flatnonzero(external_allowed).tolist(),
                                        "anchor_regions": sorted(anchor_regions), "null_is_external": False,
                                        "anchor_policy": "protect_original_ids_at_writeback",
                                        "target_acceptance": ("requires_part_correspondence"
                                                              if mode != "generic" else "observation_only"),
                                        "unmatched_target_policy": ("abstain_preserving_original_g2"
                                                                    if mode != "generic" else "observation_only"),
                                        "tie_refined": tie_refined, "change_weight": change_weight,
                                        "no_evidence_regions": np.flatnonzero(~has_evidence).tolist(), "many_to_one": True})
    except (ImportError, RuntimeError, ValueError) as error:
        return preserve_result(regions, "solver_error", reference_uid=reference_uid, pose=effective_pose,
                               mode=mode, error=f"{type(error).__name__}: {error}")
