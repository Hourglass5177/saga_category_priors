"""CPU decisions for category-relation observations on a frozen Gaussian scene.

Models, GT and member extraction are deliberately outside this module. Call the
existing ``effective_repair_core.g2_members`` on measured target/external masks,
then pass its confirmed IDs to ``apply_scene_deltas``. No visibility or G2
threshold is changed here.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from itertools import combinations

import numpy as np

from .object_verification.observation import CameraView, cameras_independent
from .prediction_contract import normalize_prediction, normalize_score


def _geometry(provider, camera_uid, source_uid=None):
    if callable(provider):
        value = provider(camera_uid) if source_uid is None else provider(source_uid, camera_uid)
    else:
        values = provider.get(source_uid, provider) if source_uid is not None else provider
        value = values.get(camera_uid)
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = CameraView(camera_uid, tuple(value['view_ray']), tuple(value['camera_center']), value['depth'])
    if not isinstance(value, CameraView) or value.camera_uid != camera_uid:
        raise ValueError('camera geometry must match its camera UID')
    return value


def select_common_views(ranked_visible_counts, camera_geometry, *, excluded_views=(), max_views=4):
    """Select up to four independent construction cameras, excluding every H.

    Rows contain ``camera_uid``, ``count`` and optionally ``image_name``.
    ``camera_geometry`` is a camera-UID mapping (CameraView or its field dict)
    or callable(camera_uid); a None entry means unavailable geometry. The caller
    supplies the *scene-wide* union of held-out cameras as ``excluded_views``.
    """
    if not isinstance(max_views, int) or not 1 <= max_views <= 4:
        raise ValueError('max_views must be between one and four')
    excluded = set(excluded_views)
    rows = sorted(ranked_visible_counts, key=lambda r: (-int(r['count']), r.get('image_name', r['camera_uid'])))
    chosen, geometries, seen = [], [], set()
    for row in rows:
        uid = row['camera_uid']
        if uid in excluded or uid in seen or int(row['count']) <= 0:
            continue
        seen.add(uid)
        geometry = _geometry(camera_geometry, uid)
        if geometry is None or not all(cameras_independent(geometry, old) for old in geometries):
            continue
        chosen.append(uid)
        geometries.append(geometry)
        if len(chosen) == max_views:
            break
    return chosen


def group_identities(source_uids, whole_observations, identity_judgements, camera_geometry, *, b0_uids=()):
    """Group sources only on explicit, independent, per-view identity evidence.

    Adopted observation rows: ``source_uid, camera_uid, observation_uid, whole``;
    whole=True records a positively identified visible whole-object observation.
    There is one adopted observation per source/camera. Judgement rows contain
    ``left, right, camera_uid, relation`` with relation same/different/unknown.
    Same requires two independent cameras for *both* sources; repeated judgements
    in one camera are one vote. Any observed different verdict vetoes a merge.

    Geometry can be {camera_uid: CameraView}, {source_uid: {camera_uid: ...}},
    or callable(source_uid, camera_uid). B0 UIDs are explicitly supplied or
    recognized by the existing :B0: / B0: naming. No class, overlap or member
    counts are used. An ambiguous transitive component remains separate rather
    than being arbitrarily partitioned. Two distinct B0 identities are never
    collapsed here. A single-view new proposal remains an eligible singleton.

    Returns JSON-ready groups, source_to_uid and pair decisions. Every supplied
    source remains in a group, including unlocalized/unknown sources.
    """
    sources = sorted(set(source_uids))
    if any(not isinstance(uid, str) or not uid for uid in sources):
        raise ValueError('source UIDs must be nonempty strings')
    source_set = set(sources)
    baselines = set(b0_uids) | {u for u in sources if ':B0:' in u or u.startswith('B0:')}
    if not baselines <= source_set:
        raise ValueError('B0 identities must be present in source_uids')
    observations = {}
    for row in whole_observations:
        key = (row['source_uid'], row['camera_uid'])
        if key[0] not in source_set or not row.get('observation_uid'):
            raise ValueError('observation must identify a supplied source and saved observation')
        if not isinstance(row.get('whole'), (bool, np.bool_)):
            raise ValueError('whole must be a boolean; false preserves uncertain observations')
        value = (row['observation_uid'], bool(row['whole']))
        if key in observations and observations[key] != value:
            raise ValueError('choose one adopted observation per source/camera before grouping')
        observations[key] = value
    evidence = defaultdict(lambda: defaultdict(set))
    for row in identity_judgements:
        left, right = row['left'], row['right']
        relation, camera = row['relation'], row['camera_uid']
        if left not in source_set or right not in source_set or left == right:
            raise ValueError('identity judgement needs two distinct supplied sources')
        if relation not in {'same', 'different', 'unknown'}:
            raise ValueError('identity relation must be same, different or unknown')
        pair = tuple(sorted((left, right)))
        # Model text without both adopted visible observations is not evidence.
        grounded = all(observations.get((u, camera), (None, False))[1] for u in pair)
        evidence[pair][relation if grounded else 'unknown'].add(camera)
    edges, decisions = set(), []
    for pair, votes in sorted(evidence.items()):
        independent = None
        for first, second in combinations(sorted(votes['same']), 2):
            valid = True
            for source in pair:
                a = _geometry(camera_geometry, first, source)
                b = _geometry(camera_geometry, second, source)
                if a is None or b is None or not cameras_independent(a, b):
                    valid = False
                    break
            if valid:
                independent = [first, second]
                break
        confirmed = independent is not None and not votes['different']
        if confirmed:
            edges.add(pair)
        decisions.append(dict(left=pair[0], right=pair[1], confirmed_same=confirmed,
            same_views=sorted(votes['same']), different_views=sorted(votes['different']),
            unknown_views=sorted(votes['unknown']), independent_pair=independent,
            reason='different_evidence' if votes['different'] else
                   'independent_same' if confirmed else 'insufficient_independent_same'))
    adjacency = {u: set() for u in sources}
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    groups, source_to_uid, visited = [], {}, set()
    for seed in sources:
        if seed in visited:
            continue
        component, pending = set(), [seed]
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            pending.extend(adjacency[current] - component)
        visited.update(component)
        ordered = sorted(component)
        clique = all(pair in edges for pair in combinations(ordered, 2))
        ambiguous = not clique or len(component & baselines) > 1
        partitions = [[u] for u in ordered] if ambiguous else [ordered]
        for members in partitions:
            baseline = sorted(set(members) & baselines)
            uid = baseline[0] if baseline else min(members)
            views = sorted({camera for (source, camera), (_, whole) in observations.items()
                            if source in members and whole})
            status = ('ambiguous_identity' if ambiguous else 'merged' if len(members) > 1 else
                      'baseline' if baseline else 'single_view' if len(views) == 1 else
                      'observed' if views else 'unlocalized')
            groups.append(dict(uid=uid, source_uids=members, b0_uid=baseline[0] if baseline else None,
                               whole_views=views, eligible=bool(baseline or views), status=status))
            source_to_uid.update({source: uid for source in members})
    return dict(groups=sorted(groups, key=lambda row: row['uid']),
                source_to_uid=source_to_uid, decisions=decisions)


def _ids(values, *, point_count=None):
    values = np.asarray(list(values) if isinstance(values, (set, frozenset)) else values)
    if values.size == 0:
        return np.empty(0, np.int64)
    if values.ndim != 1 or values.dtype.kind not in 'iu' or np.any(values < 0):
        raise ValueError('confirmed member IDs must be a one-dimensional nonnegative integer array')
    if point_count is not None and np.any(values >= point_count):
        raise ValueError('confirmed member ID outside the frozen Gaussian domain')
    return np.unique(values.astype(np.int64))


def membership_delta(old_members, confirmed_target, confirmed_external):
    """Keep unknown old members; contradictory target/external evidence abstains.

    Conflicts stay in the object only if they were already members. Neither an
    absent observation nor a class disagreement is an external observation.
    """
    old, target, external = map(_ids, (old_members, confirmed_target, confirmed_external))
    return np.union1d(np.setdiff1d(old, np.setdiff1d(external, target)),
                      np.setdiff1d(target, external))


def apply_scene_deltas(baseline, proposals, *, scene_id):
    """Apply G2-confirmed deltas once, retaining object UIDs and unknown classes.

    Each proposal has ``uid, confirmed_target, confirmed_external`` plus optional
    ``class, score, source_uids``. Repeated rows for the same UID are pooled as
    evidence, never emitted as separate instances. baseline uses point_labels
    and instances; absent object_uid is named {scene_id}:B0:{numeric_id:06d}.

    A retained baseline owner competes with incoming claims. Multiple different
    UIDs claiming a point keep its *original* owner; a disputed previously
    unassigned point remains -1. An explicit external release can transfer to a
    sole other claimant. A target/external conflict cannot release an old point.
    There is no minimum view/count/class gate here: G2 extraction is upstream.

    Returns {payload, summary, objects}. payload is directly JSON-serializable
    and includes the full Gaussian point_labels and all nonempty instances,
    including class='unknown'. Numeric export IDs may compact; object_uid stays
    stable. objects records empty/contested proposals as well as emitted ones.
    """
    raw = np.asarray(baseline['point_labels'])
    if raw.ndim != 1 or raw.dtype.kind not in 'iu' or np.any(raw < -1):
        raise ValueError('baseline requires one integer label >= -1 per Gaussian')
    old = raw.astype(np.int64, copy=True)
    n = len(old)
    metadata, raw_by_uid = {}, {}
    for key, value in baseline['instances'].items():
        numeric = int(key)
        if numeric < 0 or numeric in metadata:
            raise ValueError('baseline IDs must be unique nonnegative integers')
        meta = dict(value)
        uid = meta.get('object_uid') or f'{scene_id}:B0:{numeric:06d}'
        if uid in raw_by_uid:
            raise ValueError('baseline object UIDs must be unique')
        meta['object_uid'] = uid
        normalize_score(meta['score'])
        metadata[numeric] = meta
        raw_by_uid[uid] = numeric
    if set(np.unique(old[old >= 0])) != set(metadata):
        raise ValueError('baseline labels and declared instances must agree')
    grouped = defaultdict(list)
    for proposal in proposals:
        uid = proposal['uid']
        if not isinstance(uid, str) or not uid:
            raise ValueError('proposal UID must be a nonempty string')
        grouped[uid].append(proposal)
    next_id = max(metadata, default=-1) + 1
    targets, records = {}, {}
    labels = old.copy()
    for uid, rows in sorted(grouped.items()):
        target = np.unique(np.concatenate([_ids(r.get('confirmed_target', ()), point_count=n) for r in rows]))
        external = np.unique(np.concatenate([_ids(r.get('confirmed_external', ()), point_count=n) for r in rows]))
        is_existing = uid in raw_by_uid
        if not is_existing:
            raw_by_uid[uid] = next_id
            metadata[next_id] = dict(object_uid=uid, **{'class': 'unknown'}, score=0.0)
            next_id += 1
        numeric = raw_by_uid[uid]
        old_members = np.flatnonzero(old == numeric) if is_existing else np.empty(0, np.int64)
        conflict = np.intersect1d(target, external)
        releases = np.intersect1d(old_members, np.setdiff1d(external, target))
        labels[releases] = -1
        targets[uid] = np.setdiff1d(target, external)
        meta = metadata[numeric]
        supplied_classes = [r['class'] for r in rows if 'class' in r]
        if any(value is not None and not isinstance(value, str) for value in supplied_classes):
            raise ValueError('class must be a nonempty name or unknown')
        classes = {value.strip() if value is not None and value.strip() else 'unknown'
                   for value in supplied_classes}
        scores = [normalize_score(r['score']) for r in rows if r.get('score') is not None]
        if classes:
            meta['class'] = next(iter(classes)) if len(classes) == 1 else 'unknown'
            meta['score'] = min(scores) if scores else 0.0
        elif not is_existing and scores:
            meta['score'] = min(scores)
        meta['source_uids'] = sorted(set(meta.get('source_uids', ())) |
                                     {source for r in rows for source in r.get('source_uids', (uid,))})
        records[uid] = dict(old_count=len(old_members), confirmed_target_count=len(target),
            confirmed_external_count=len(external), local_conflict_count=len(conflict),
            requested_release_count=len(releases), proposed_row_count=len(rows))
    # Retained original ownership counts as one claim, even without a proposal.
    claims = (labels >= 0).astype(np.int32)
    sole_owner = labels.copy()
    for uid, target in targets.items():
        numeric = raw_by_uid[uid]
        incoming = target[labels[target] != numeric]
        claims[incoming] += 1
        sole_owner[incoming] = numeric
    unique = claims == 1
    labels[unique] = sole_owner[unique]
    contested = claims > 1
    labels[contested] = old[contested]
    for numeric, meta in metadata.items():
        meta['point_count'] = int(np.count_nonzero(labels == numeric))
    normalized = normalize_prediction(labels, metadata)
    payload = dict(point_labels=normalized.point_labels.tolist(), instances=normalized.instances,
                   prediction_contract=normalized.audit, repair_policy='category-relation-delta')
    for uid, row in records.items():
        numeric = raw_by_uid[uid]
        assigned = np.flatnonzero(labels == numeric)
        row.update(final_count=len(assigned), export_id=normalized.export_id_by_raw.get(numeric),
                   contested_target_count=int(np.count_nonzero(contested[targets[uid]])))
    return dict(payload=payload, objects=records, summary=dict(
        input_proposal_count=sum(len(rows) for rows in grouped.values()),
        proposed_object_count=len(grouped), final_instance_count=len(normalized.instances),
        contested_point_count=int(contested.sum()),
        unknown_contested_point_count=int(np.count_nonzero(contested & (old < 0))),
        changed_gaussian_count=int(np.count_nonzero(labels != old))))


__all__ = ['select_common_views', 'group_identities', 'membership_delta', 'apply_scene_deltas']
