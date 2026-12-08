"""Class-specific small-object candidates from per-Gaussian 2D class votes.

The global clustering samples 10k of ~1.4M Gaussians, so a 200-Gaussian object is
usually never sampled (structural loss, ledger 1.4). This module forms objects directly
from the 2D evidence instead:

1. votes: for every Gaussian, the pixels where it is the strongest contributor
   (``render_with_max_contributor``) and how many of them lie inside a GroundingDINO+SAM
   mask of each SAGA20 class (masks of one class are unioned per view);
2. ``spread_votes``: Gaussians seen in >= ``min_seen`` pixels get their own ratio, the
   rest (most Gaussians of a small object) the mean ratio of their ``k`` nearest observed
   Gaussians within ``radius``;
3. ``components_for_class``: Gaussians voting >= ``vote_min`` for class c, grouped into
   3D connected components (``cc_radius``), >= ``min_component`` Gaussians each;
4. ``build_candidates``: one candidate per component for every class of the small-object
   channel, with the class size prior's verdict (``PriorTable`` range gate).

The small-object channel is decided by the prior itself (``small_channel_classes``): the
classes whose prior mean OBB diagonal is within the frozen small-object threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


APPEND_LOW, APPEND_HIGH = 0.05, 0.2


@dataclass(frozen=True)
class GvoteParams:
    min_seen: int = 3
    propagate: str = "knn"
    k: int = 8
    radius: float = 0.05
    vote_min: float = 0.5
    cc_radius: float = 0.03
    min_component: int = 10
    max_selected: int = 400000


def small_channel_classes(priors, classes, threshold_m: float) -> list[str]:
    """Classes whose prior mean extents have a diagonal <= ``threshold_m`` (GT-free)."""
    chosen = []
    for name in classes:
        entry = priors.table.get(name)
        if entry is not None and float(np.linalg.norm(np.exp(entry[0]))) <= threshold_m:
            chosen.append(name)
    return chosen


def full_seen(ids: np.ndarray, seen: np.ndarray, count: int) -> np.ndarray:
    result = np.zeros(count, dtype=np.int64)
    result[ids] = seen
    return result


def spread_votes(xyz, ids, seen, hits, count, min_seen, propagate, k, radius):
    """Per-Gaussian vote ratio (count x classes); unobserved rows NaN unless propagated."""
    from scipy.spatial import cKDTree

    ratio = np.full((count, hits.shape[1]), np.nan, dtype=np.float32)
    observed = seen >= min_seen
    obs_ids = ids[observed]
    ratio[obs_ids] = hits[observed] / seen[observed][:, None]
    if propagate == "knn" and len(obs_ids):
        missing = np.setdiff1d(np.arange(count), obs_ids, assume_unique=False)
        tree = cKDTree(xyz[obs_ids])
        distance, nearest = tree.query(xyz[missing], k=k, distance_upper_bound=radius, workers=-1)
        if k == 1:
            distance, nearest = distance[:, None], nearest[:, None]
        observed_ratio = ratio[obs_ids]
        for start in range(0, len(missing), 200000):
            part = slice(start, start + 200000)
            valid = np.isfinite(distance[part])
            has = valid.any(axis=1)
            safe = np.where(valid, nearest[part], 0)
            gathered = observed_ratio[safe]  # rows x k x classes
            gathered[~valid] = 0.0
            mean = gathered.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)[:, None]
            ratio[missing[part][has]] = mean[has]
    return ratio


def components_for_class(xyz, selected, cc_radius, min_component):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if len(selected) < min_component:
        return []
    pairs = cKDTree(xyz[selected]).query_pairs(cc_radius, output_type="ndarray")
    n = len(selected)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) \
        if len(pairs) else coo_matrix((n, n))
    _, comp = connected_components(graph, directed=False)
    order = np.argsort(comp, kind="stable")
    bounds = np.flatnonzero(np.diff(comp[order])) + 1
    groups = np.split(selected[order], bounds)
    return [g for g in groups if len(g) >= min_component]


def build_candidates(xyz, ratio, seen_all, channel, saga20, params: GvoteParams, priors=None):
    """Candidates of the channel classes: members, mean vote, observed share, prior verdict."""
    from category_priors.size_prior import robust_extents

    candidates = []
    for name in channel:
        ci = saga20.index(name)
        column = np.nan_to_num(ratio[:, ci], nan=0.0)
        selected = np.flatnonzero(column >= params.vote_min)
        if len(selected) > params.max_selected:
            continue
        for members in components_for_class(xyz, selected, params.cc_radius,
                                            params.min_component):
            extents = robust_extents(xyz[members].astype(np.float64))
            record = {"class": name, "members": np.sort(members).astype(np.int64),
                      "mean_vote": float(column[members].mean()),
                      "observed_frac": float(np.mean(seen_all[members] >= params.min_seen)),
                      "extents_m": extents, "prior_keep": True, "prior_excess": None}
            if priors is not None and name in priors.table:
                weight, excess = priors.weight(name, extents)
                record["prior_keep"] = bool(weight >= 0.5)
                record["prior_excess"] = None if excess is None else float(excess)
            candidates.append(record)
    return candidates


def candidate_score(record: dict, rule: str) -> float:
    """s1 mean vote; s2 x prior typicality (1 - excess/2); s3 x observed share."""
    vote = float(record["mean_vote"])
    if rule == "s1":
        return vote
    if rule == "s2":
        excess = record.get("prior_excess")
        return vote * (1.0 if excess is None else float(np.clip(1.0 - excess / 2.0, 0.0, 1.0)))
    if rule == "s3":
        return vote * float(record["observed_frac"])
    raise ValueError(f"unknown score rule {rule!r}")


def save_candidates(path, candidates: list[dict]) -> None:
    members = [c["members"] for c in candidates]
    offsets = np.cumsum([0] + [len(m) for m in members]).astype(np.int64)
    np.savez_compressed(
        path,
        members=np.concatenate(members) if members else np.zeros(0, np.int64),
        offsets=offsets,
        classes=np.asarray([c["class"] for c in candidates]),
        mean_vote=np.asarray([c["mean_vote"] for c in candidates], dtype=np.float64),
        observed_frac=np.asarray([c["observed_frac"] for c in candidates], dtype=np.float64),
        prior_keep=np.asarray([c["prior_keep"] for c in candidates], dtype=bool),
        prior_excess=np.asarray([np.nan if c["prior_excess"] is None else c["prior_excess"]
                                 for c in candidates], dtype=np.float64),
    )


def load_candidates(path) -> list[dict]:
    data = np.load(path, allow_pickle=False)
    offsets = data["offsets"]
    result = []
    for i in range(len(offsets) - 1):
        excess = float(data["prior_excess"][i])
        result.append({"class": str(data["classes"][i]),
                       "members": data["members"][offsets[i]:offsets[i + 1]],
                       "mean_vote": float(data["mean_vote"][i]),
                       "observed_frac": float(data["observed_frac"][i]),
                       "prior_keep": bool(data["prior_keep"][i]),
                       "prior_excess": None if np.isnan(excess) else excess})
    return result


class GaussianVoteAccumulator:
    """Per-Gaussian 2D class votes, accumulated inside semantic voting's render loop.

    ``seen[g]``: pixels where Gaussian g is the strongest contributor; ``hits[g, c]``: those
    pixels lying inside a mask of SAGA20 class c (masks of one class unioned per view).
    ``label_to_class`` maps the 32 prompt-class indices to SAGA20 indices (-1: none).
    """

    def __init__(self, count: int, label_to_class: list[int], n_classes: int):
        import torch

        self.count, self.n_classes = int(count), int(n_classes)
        self.label_to_class = list(label_to_class)
        self.seen = torch.zeros(self.count, dtype=torch.int32)
        self.hits = torch.zeros(self.count * self.n_classes, dtype=torch.int32)

    def add(self, contributor, valid, masks, labels) -> None:
        import torch

        ids = contributor[valid]
        self.seen.index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        unions: dict[int, "torch.Tensor"] = {}
        for mask, label in zip(masks, labels.tolist()):
            ci = self.label_to_class[int(label)]
            if ci < 0:
                continue
            unions[ci] = unions[ci] | mask if ci in unions else mask.clone()
        for ci, union in unions.items():
            hit = contributor[union & valid]
            self.hits.index_add_(0, hit * self.n_classes + ci,
                                 torch.ones_like(hit, dtype=torch.int32))

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(ids, seen, hits) of the observed Gaussians, the ``--save-votes`` layout."""
        seen = self.seen.numpy()
        ids = np.flatnonzero(seen > 0)
        return ids, seen[ids], self.hits.numpy().reshape(self.count, self.n_classes)[ids]


def label_to_saga20(classes_32, saga20) -> list[int]:
    alias = {"flower": "plant", "foliage": "plant", "lighting": "lamp"}
    result = []
    for name in classes_32:
        name = alias.get(name, name)
        result.append(saga20.index(name) if name in saga20 else -1)
    return result


def merge_scene(output: dict, xyz: np.ndarray, candidates: list[dict], *, gate: str,
                take: str, score_rule: str, rank: str, dedup_iou: float, min_points: int,
                channel: set[str]) -> tuple[dict, list[dict]]:
    from category_priors.prediction_contract import normalize_prediction
    from category_priors.prediction_finalization import oriented_bbox_by_raw

    labels = np.asarray(output["point_labels"], dtype=np.int64).copy()
    instances = {int(k): dict(v) for k, v in output["instances"].items()}
    is_big = np.asarray(output["is_big_gaussian"], dtype=bool)
    owners_all, counts_all = np.unique(labels[labels >= 0], return_counts=True)
    sizes = {int(k): int(v) for k, v in zip(owners_all, counts_all)}
    protected = {key for key, meta in instances.items()
                 if str(meta.get("class", "")).lower() in channel}

    pool = [c for c in candidates if gate == "none" or c["prior_keep"]]
    for c in pool:
        c["score_raw"] = candidate_score(c, score_rule)
    pool.sort(key=lambda c: -c["score_raw"])
    next_id = max(instances, default=-1) + 1
    records, added = [], {}
    for c in pool:
        members = c["members"]
        current = labels[members]
        record = {"class": c["class"], "support": int(len(members)),
                  "score_raw": round(c["score_raw"], 4)}
        owners, counts = np.unique(current[current >= 0], return_counts=True)
        duplicate = False
        for owner, inter in zip(owners, counts):
            union = len(members) + sizes.get(int(owner), 0) - int(inter)
            if inter / union >= dedup_iou:
                duplicate = True
                break
        if duplicate:
            record["result"] = "duplicate"
            records.append(record)
            continue
        if take == "background":
            free = current == -1
        else:
            blocked = np.asarray(sorted(protected | set(added)), dtype=np.int64)
            free = (current == -1) | ((current >= 0) & ~np.isin(current, blocked))
        chosen = members[free]
        if len(chosen) < min_points:
            record["result"] = "too_few"
            records.append(record)
            continue
        previous = labels[chosen]
        for owner, lost in zip(*np.unique(previous[previous >= 0], return_counts=True)):
            sizes[int(owner)] -= int(lost)
        labels[chosen] = next_id
        sizes[next_id] = int(len(chosen))
        score = c["score_raw"] if rank == "mixed" else \
            APPEND_LOW + (APPEND_HIGH - APPEND_LOW) * min(max(c["score_raw"], 0.0), 0.999999)
        added[next_id] = {"class": c["class"], "score": float(score)}
        record.update({"result": "added", "points": int(len(chosen)), "id": next_id})
        records.append(record)
        next_id += 1

    if added:
        bbox = oriented_bbox_by_raw(labels, xyz, is_big)
        for key, meta in added.items():
            meta["bbox"] = list(bbox[key])
            instances[key] = meta
    # an instance that lost all its points to candidates disappears in normalisation
    contracted = normalize_prediction(labels, {str(k): v for k, v in instances.items()})
    merged = {"point_labels": contracted.point_labels.tolist(),
              "is_big_gaussian": output["is_big_gaussian"],
              "is_transparent_gaissian": output["is_transparent_gaissian"],
              "instances": contracted.instances,
              "prediction_contract": contracted.audit}
    return merged, records


