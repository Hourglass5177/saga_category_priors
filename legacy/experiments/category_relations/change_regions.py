"""CPU colors for actual ownership changes and evaluation-mapping diagnostics.

No torch/model import or annotation read occurs at import time. The caller owns
native Gaussian rendering and must use each job's four frozen report cameras.
Evaluation-vertex error fractions are mapping diagnostics, not Gaussian truth.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


GRAY = (72, 72, 72)
ADDED = (35, 220, 125)
REMOVED = (245, 65, 65)
ERROR = (255, 30, 35)
NEW_ARMS = ('A', 'B', 'C', 'D', 'E')
CHANGE_PAIRS = (('A', 'B'), ('B', 'C'), ('C', 'D'), ('E', 'D'), ('B', 'D'),
                *(( 'B0', arm) for arm in NEW_ARMS))


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _labels(prediction):
    labels = _array(getattr(prediction, 'instance_ids', prediction))
    if labels.ndim != 1 or labels.dtype.kind not in 'iu' or np.any(labels < 0):
        raise ValueError('Expected frozen positive slot IDs with background zero')
    return labels


def canonical_owner_arrays(predictions, identities, source_to_uid):
    """Use one integer UID vocabulary across arms; do not compare export IDs."""
    canonical, labels_by_arm = {}, {}
    for arm, prediction in predictions.items():
        labels = _labels(prediction)
        labels_by_arm[arm] = labels
        rows = {}
        for row in identities[arm]:
            uid = str(row['uid'])
            if row.get('uid_fallback'):
                # Historical numeric IDs have no cross-arm identity claim.
                uid = arm + ':unbound:' + uid
            else:
                uid = str(source_to_uid.get(uid, uid))
            rows[int(row['slot_id'])] = uid
        if set(np.unique(labels[labels > 0]).tolist()) - set(rows):
            raise ValueError('An active prediction slot has no UID metadata')
        canonical[arm] = rows
    if len({len(labels) for labels in labels_by_arm.values()}) > 1:
        raise ValueError('All conditions must use the same original Gaussian order')
    vocabulary = {uid: index + 1 for index, uid in enumerate(sorted(
        {uid for rows in canonical.values() for uid in rows.values()}))}
    result = {}
    for arm, labels in labels_by_arm.items():
        largest = max(int(labels.max()) if len(labels) else 0, max(canonical[arm], default=0))
        palette = np.zeros(largest + 1, dtype=np.int32)
        for slot, uid in canonical[arm].items():
            palette[slot] = vocabulary[uid]
        result[arm] = palette[labels]
    return result


def owner_change_masks(before, after):
    """A transfer belongs to both the added and removed images."""
    before, after = np.asarray(before), np.asarray(after)
    if before.shape != after.shape or before.ndim != 1:
        raise ValueError('Owner arrays must share the original Gaussian domain')
    changed = before != after
    return dict(added=changed & (after > 0), removed=changed & (before > 0),
                reassigned=changed & (before > 0) & (after > 0))


def binary_colors(mask, foreground):
    mask = np.asarray(mask, dtype=bool)
    colors = np.full((len(mask), 3), GRAY, dtype=np.uint8)
    colors[mask] = foreground
    return colors


def mapping_error_statistics(prediction_ids, target_ids, mapping, matched_gt_by_prediction):
    """Aggregate the existing assignment's vertex errors onto original indices.

    Fraction uses every valid corresponding evaluation vertex as denominator.
    Ignore vertices never count as correct. No valid correspondence gives NaN,
    not zero. Mixed correct/error and valid/ignored correspondences remain
    explicit instead of becoming a binary Gaussian annotation.
    """
    prediction_ids = _labels(prediction_ids)
    target_ids, mapping = np.asarray(target_ids), np.asarray(mapping)
    count = len(prediction_ids)
    if (target_ids.ndim != 1 or mapping.shape != target_ids.shape or
            target_ids.dtype.kind not in 'iu' or mapping.dtype.kind not in 'iu' or
            np.any(target_ids < -1) or np.any(mapping < -1) or
            (len(mapping) and int(mapping.max()) >= count)):
        raise ValueError('Expected existing aligned evaluation instance IDs and vertex-to-Gaussian mapping')
    observed = mapping >= 0
    valid = observed & (target_ids >= 0)
    observed_counts = np.bincount(mapping[observed], minlength=count).astype(np.int64)
    valid_counts = np.bincount(mapping[valid], minlength=count).astype(np.int64)
    ignored_counts = observed_counts - valid_counts
    matched = np.zeros(int(prediction_ids.max()) + 1 if count else 1, dtype=np.int64)
    for prediction_id, gt_id in matched_gt_by_prediction.items():
        pid, gid = int(prediction_id), int(gt_id)
        if pid <= 0 or pid >= len(matched) or gid <= 0:
            raise ValueError('Evaluation assignment must identify active prediction and positive GT slots')
        matched[pid] = gid
    predicted_vertices = prediction_ids[mapping[valid]]
    assigned_gt = matched[predicted_vertices]
    errors = (predicted_vertices > 0) & ((assigned_gt <= 0) | (assigned_gt != target_ids[valid]))
    error_counts = np.bincount(mapping[valid][errors], minlength=count).astype(np.int64)
    fraction = np.full(count, np.nan, dtype=np.float32)
    np.divide(error_counts, valid_counts, out=fraction, where=valid_counts > 0)
    return dict(fraction=fraction, error_counts=error_counts, valid_counts=valid_counts,
        observed_counts=observed_counts, ignored_counts=ignored_counts,
        mixed_correct_error=(error_counts > 0) & (error_counts < valid_counts),
        mixed_valid_ignored=(valid_counts > 0) & (ignored_counts > 0))


def error_fraction_colors(statistics):
    """Gray means no highlighted error or unknown, never proof of correctness."""
    fraction = np.asarray(statistics['fraction'])
    weight = np.nan_to_num(fraction, nan=0.0)[:, None]
    color = np.asarray(GRAY, dtype=np.float32) + weight * (
        np.asarray(ERROR, dtype=np.float32) - np.asarray(GRAY, dtype=np.float32))
    return np.clip(np.rint(color), 0, 255).astype(np.uint8)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def _resolve(base, value):
    path = Path(value)
    return path if path.is_absolute() else Path(base) / path


def iter_change_color_jobs(base, sid, grid_by_arm, identities_by_arm, evaluation):
    """Yield {key, colors:uint8[N,3], title, metadata} for the existing renderer.

    ``grid_by_arm`` and ``identities_by_arm`` contain this scene only, as passed
    to report.render_scene. Only this function reads evaluation arrays, after
    both completion flags. Numeric fractions/counts are saved next to the
    rendering outputs; metadata contains JSON-safe paths and summaries.
    """
    base = Path(base)
    manifest = _read(base / 'manifest.json')
    if manifest.get('predictions_complete') is not True or evaluation.get('complete') is not True:
        raise RuntimeError('Change-region diagnostics require completed predictions and evaluation')
    spec = next(row for row in manifest['scenes'] if row['scene_id'] == sid)
    cameras = spec['report_camera_uids']
    if len(cameras) != 4 or len(set(cameras)) != 4:
        raise ValueError('Use the existing four frozen H cameras for change-region figures')
    source_to_uid = _read(base / 'objects.json')['source_to_uid']
    owners = canonical_owner_arrays(grid_by_arm, identities_by_arm, source_to_uid)
    common = dict(scene_id=sid, camera_uids=list(cameras), camera_policy='four_frozen_H_only',
                  point_domain='all_original_Gaussians_in_original_order', gray_rgb=list(GRAY))
    for before, after in CHANGE_PAIRS:
        if before not in owners or after not in owners:
            continue
        masks = owner_change_masks(owners[before], owners[after])
        for kind, color, label in (('added', ADDED, '新增成员'), ('removed', REMOVED, '删除成员')):
            yield dict(key=f'{after}_vs_{before}-{kind}', colors=binary_colors(masks[kind], color),
                title=f'{after} vs {before}：{label}', metadata=dict(common, kind=kind,
                    baseline=before, updated=after, comparison=f'{after}_vs_{before}',
                    highlighted_gaussians=int(masks[kind].sum()), reassigned_gaussians=int(masks['reassigned'].sum()),
                    highlighted_rgb=list(color), identity_policy='frozen_source_to_uid_before_owner_comparison',
                    note='Ownership transfer appears in both images; gray is all remaining original Gaussians'))
    directory = base / 'renderings' / sid / 'change-regions'
    for domain_name in ('legacy38', 'full103'):
        domain = evaluation['domains'][domain_name]
        source = domain['inputs'][sid]
        with np.load(_resolve(base, source['target_path']), allow_pickle=False) as archive:
            target = archive['instance_ids']
        mapping = np.load(_resolve(base, source['mapping_path']), allow_pickle=False)
        for arm, prediction in grid_by_arm.items():
            report = domain['conditions'][arm]['scenes'][sid]
            assignment = {}
            for row in report['instances']:
                pid = int(row['prediction_id'])
                if pid > 0:
                    if pid in assignment:
                        raise ValueError('Existing one-to-one evaluation report assigns a prediction twice')
                    assignment[pid] = int(row['instance_id'])
            statistics = mapping_error_statistics(_labels(prediction), target, mapping, assignment)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f'{domain_name}-{arm}-mapping.npz'
            np.savez_compressed(path, **statistics)
            valid = statistics['valid_counts'] > 0
            yield dict(key=f'{domain_name}-{arm}-mapped-errors', colors=error_fraction_colors(statistics),
                title=f'{domain_name} / {arm}：评价顶点映射误收比例', metadata=dict(common,
                    kind='evaluation_vertex_mapping_error', domain=domain_name, arm=arm, statistics_path=str(path),
                    fraction_definition='error_valid_evaluation_vertices / all_valid_corresponding_evaluation_vertices',
                    assignment='existing_maximum_sum_IoU_one_to_one_geometry_report_not_semantic_matching',
                    unmatched_prediction='every_valid_foreground_vertex_is_error',
                    unknown_policy='no_valid_mapping_fraction_is_NaN_and_gray; ignored_vertices_never_count_as_correct',
                    semantic_unknown_policy='positive_instance_geometry_retained_exactly_as_existing_evaluation',
                    fraction_color_endpoints=[list(GRAY), list(ERROR)],
                    valid_mapped_gaussians=int(valid.sum()), no_valid_mapping_gaussians=int((~valid).sum()),
                    highlighted_gaussians=int((statistics['error_counts'] > 0).sum()),
                    mixed_correct_error_gaussians=int(statistics['mixed_correct_error'].sum()),
                    mixed_valid_ignored_gaussians=int(statistics['mixed_valid_ignored'].sum()),
                    valid_evaluation_vertices=int(statistics['valid_counts'].sum()),
                    error_evaluation_vertices=int(statistics['error_counts'].sum()),
                    ignored_mapped_evaluation_vertices=int(statistics['ignored_counts'].sum()),
                    unmapped_evaluation_vertices=int(np.count_nonzero(mapping < 0)),
                    note='Evaluation-vertex mapping diagnostic, not Gaussian ground truth. Gray is not proof of correctness.'))


__all__ = ['canonical_owner_arrays', 'owner_change_masks', 'mapping_error_statistics',
           'error_fraction_colors', 'iter_change_color_jobs']
