"""Freeze common CPU inputs; never construct a renderer or open GT arrays.

Run in the existing DEV2 runtime, where the original formal asset paths remain
mounted. Member arrays stay in FrozenSceneAssets and are addressed by stable UID.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from category_priors.category_relations import select_common_views
from category_priors.object_verification.frozen_scene import FrozenSceneAssets
from category_priors.object_verification.observation import CameraView
from .common import ARMS, DIAGNOSTICS, LEGACY, OUTPUT, SCENES, freeze_json, interior_point, read, runtime_path, slug, write
from .knowledge import cards


FULL_MANIFEST = Path('/saga-validation/joint-instance/manifest.json')


def json_value(value):
    """Canonicalize dataclass tuples for freeze_json's subsequent comparisons."""
    return json.loads(json.dumps(value, allow_nan=False))


def diagnostic_views(diagnostics):
    """Exclude every existing local and diagnostic-panel held-out camera."""
    excluded = {sid: set() for sid in SCENES}
    records, plans, cache_roots = [], [], []
    expected_tail = None
    for mode in ('global', 'category'):
        source = runtime_path(Path(diagnostics) / 'object-explanation-semantic-v2-20260919/before' / mode)
        plan = read(source / 'plan.json')
        plans.append(plan)
        cache_roots.append(source)
        for key in ('reference', 'shared_output', 'saved_global'):
            if plan.get(key):
                cache_roots.append(runtime_path(plan[key]))
        local_cases = [case for case in plan['local_cases'] if case['scene_id'] in excluded]
        if len(local_cases) != 10 or any(len(case['views']) < 3 for case in local_cases):
            raise ValueError('Incomplete original ten-local diagnostic camera roles: ' + str(source))
        for case in local_cases:
            sid = case['scene_id']
            for view in case['views'][2:]:
                uid = view['camera_uid']
                excluded[sid].add(uid)
                records.append(dict(mode=mode, kind='local', source_uid=case['candidate_uid'],
                                    camera_uid=uid, case_id=case['case_id']))
        panels = {}
        panel_paths = {}
        for sid in SCENES:
            panel_path = runtime_path(Path(diagnostics) / 'core-v7' / mode / 'diagnostic-scenes' / sid / 'panels.json')
            panel_paths[sid] = panel_path
            panels[sid] = read(panel_path) if panel_path.is_file() else {}
            # These panels include historical diagnostics beyond the five tail
            # banks. Their H images stay held out for every source in the scene.
            for uid, panel in panels[sid].items():
                heldout = panel.get('heldout')
                if heldout:
                    excluded[sid].add(heldout)
                    records.append(dict(mode=mode, kind='diagnostic_panel', source_uid=uid,
                        camera_uid=heldout, status='heldout', panel_path=str(panel_path)))
        found = set()
        for path in sorted(source.glob('tail-cache-replay/*/banks/*/bank.json')):
            uid = read(path)['uid']
            sid = uid.split(':')[0]
            if sid not in excluded or not uid.startswith(sid + ':C0:'):
                raise ValueError('Tail bank is outside the two frozen C0 scenes: ' + uid)
            panel_path = panel_paths[sid]
            heldout = panels[sid].get(uid, {}).get('heldout')
            found.add(uid)
            if heldout:
                excluded[sid].add(heldout)
            records.append(dict(mode=mode, kind='tail', source_uid=uid, camera_uid=heldout,
                status='heldout' if heldout else 'missing_optional_heldout', panel_path=str(panel_path)))
        if len(found) != 5:
            raise ValueError(f'Expected the actual five tail source banks in {source}, found {len(found)}')
        if expected_tail is None:
            expected_tail = found
        elif found != expected_tail:
            raise ValueError('The two frozen modes have different tail source UIDs')
    for sid, views in excluded.items():
        if len(views) < 4 or any(not uid.startswith(sid + ':') for uid in views):
            raise ValueError('Incomplete or cross-scene diagnostic camera roles: ' + sid)
    return excluded, records, plans, list(dict.fromkeys(cache_roots))


def geometry_for(assets, members):
    """Use the same source median and camera-independence geometry as before."""
    members = np.asarray(members, dtype=np.int64)
    if not len(members):
        return {}
    center = np.median(assets.xyz_scene[members], axis=0) * assets.scale_m_per_unit
    result = {}
    for camera in assets.cameras:
        ray = center - camera.center_m
        depth = float(np.linalg.norm(ray))
        if depth == 0 or float(camera.optical_z_m(center / assets.scale_m_per_unit)) <= 0:
            continue
        result[camera.uid] = CameraView(camera.uid, tuple(ray), tuple(camera.center_m), depth)
    return result


def cached_contributor_arrays(camera, scene_id, cache_roots, references):
    """Read existing arrays only. Missing caches never trigger measurement."""
    for root in cache_roots:
        path = runtime_path(root / 'contributors' / scene_id / (slug(camera.uid) + '.npz'))
        if path.is_file():
            references_for_camera = [dict(path=str(path), kind='old_npz')]
            break
    else:
        references_for_camera = references.get(camera.uid, [])
    for reference in references_for_camera:
        if reference.get('kind') == 'npy_record':
            root = Path(reference['path']).parents[2]
            paths = [runtime_path(root / reference['arrays'][key]['path']) for key in ('ids', 'max', 'opacity')]
            if not all(path.is_file() for path in paths):
                continue
            ids, maximum, opacity = [np.load(path, allow_pickle=False, mmap_mode='r') for path in paths]
        else:
            path = runtime_path(reference['path'])
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as archive:
                ids = archive['contributor_ids'] if 'contributor_ids' in archive else archive['ids']
                key = next(key for key in ('maximum', 'max_contribution', 'weights') if key in archive)
                maximum, opacity = archive[key], archive['opacity']
        shape = (camera.height, camera.width)
        if ids.shape != shape or maximum.shape != shape or opacity.shape != shape or ids.dtype.kind not in 'iu':
            raise ValueError('Contributor cache axes/type do not match camera ' + camera.uid)
        return dict(ids=ids, maximum=maximum, opacity=opacity,
                    positive=(ids >= 0) & (maximum > 0) & (opacity > 0))
    return None


def b0_visibility(assets, baseline, excluded, cache_roots, references):
    labels = np.asarray(baseline['point_labels'], dtype=np.int64)
    ranked = {obj.uid: [] for obj in assets.b0_scene.objects}
    missing = []
    for camera in sorted(assets.cameras, key=lambda value: value.image_name):
        if camera.uid in excluded:
            continue
        data = cached_contributor_arrays(camera, assets.scene_id, cache_roots, references)
        if data is None:
            missing.append(camera.uid)
            continue
        visible = np.unique(data['ids'][data['positive']])
        if len(visible) and int(visible[-1]) >= len(labels):
            raise ValueError('Contributor Gaussian index exceeds frozen scene: ' + camera.uid)
        owned = labels[visible]
        counts = np.bincount(owned[owned >= 0])
        for uid, identifier in assets.old_b0_ids.items():
            count = int(counts[identifier]) if identifier < len(counts) else 0
            if count:
                ranked[uid].append(dict(camera_uid=camera.uid, image_name=camera.image_name, count=count))
    return ranked, missing


def attach_view_inputs(assets, rows, cache_roots, references):
    """Locate the original anchors using positive contributors, without models."""
    members = {source.candidate_uid: (source.anchor_ids, source.support_ids) for source in assets.sources}
    members.update({obj.uid: (obj.members, obj.members) for obj in assets.b0_scene.objects})
    for row in rows:
        row['view_inputs'] = {}
    for camera in assets.cameras:
        wanted = [row for row in rows if camera.uid in row['views']]
        if not wanted:
            continue
        data = cached_contributor_arrays(camera, assets.scene_id, cache_roots, references)
        for row in wanted:
            item = dict(image_path=str(runtime_path(camera.image_path)), anchor_xy=None,
                        status='pending_contributor_cache', anchor_source=None)
            if data is not None:
                anchor_ids, support_ids = members[row['uid']]
                mask = data['positive'] & np.isin(data['ids'], anchor_ids)
                item['anchor_source'] = 'anchor_ids'
                if not mask.any():
                    mask = data['positive'] & np.isin(data['ids'], support_ids)
                    item['anchor_source'] = 'support_ids' if row['kind'] == 'C0' else 'members'
                item['anchor_xy'] = interior_point(mask)
                item['status'] = 'ready' if item['anchor_xy'] is not None else 'unlocalized'
            row['view_inputs'][camera.uid] = item


def source_row(assets, uid, kind, members, anchors, ranked, excluded, *, missing=()):
    geometry = geometry_for(assets, members)
    names = {camera.uid: camera.image_name for camera in assets.cameras}
    ranked = [dict(row, image_name=names[row['camera_uid']]) for row in ranked]
    views = select_common_views(ranked, geometry, excluded_views=excluded, max_views=4)
    status = ('pending_contributor_cache' if missing else
              'no_observation' if not views else 'single_view' if len(views) == 1 else 'ready')
    return dict(uid=uid, scene_id=assets.scene_id, kind=kind, views=views,
        camera_geometry={view: asdict(geometry[view]) for view in views}, status=status,
        view_selection_complete=not bool(missing), member_count=len(members), anchor_count=len(anchors),
        selected_visible_counts={row['camera_uid']: int(row['count']) for row in ranked if row['camera_uid'] in views},
        member_source=dict(kind='frozen_scene_assets', binding_scene_id=assets.scene_id, uid=uid,
                           member_attribute='support_ids' if kind == 'C0' else 'members',
                           anchor_attribute='anchor_ids' if kind == 'C0' else 'members'),
        missing_contributor_camera_uids=list(missing))


def existing_evaluator(full_manifest, explicit=None):
    if explicit is not None:
        path = runtime_path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    roots = [runtime_path(full_manifest).parent,
             runtime_path('/saga-validation/joint-instance'),
             Path('/mnt/data/3dgs-research/outputs/joint-instance-20261015')]
    candidates = {path for root in roots for path in
                  (root / 'evaluator').glob('*/BenchmarkScripts/3d_evaluation/evaluate_semantic_instance.py')}
    return str(sorted(candidates)[0]) if candidates else None


def prepare(output=OUTPUT, *, legacy=LEGACY, diagnostics=DIAGNOSTICS,
            full_manifest=FULL_MANIFEST, evaluator_path=None):
    output, legacy = Path(output), runtime_path(legacy)
    plan = read(legacy / 'plan.json')
    excluded, roles, diagnostic_plans, cache_roots = diagnostic_views(diagnostics)
    cache_roots = [output, legacy, *cache_roots]
    references = {}
    for source_plan in (plan, *diagnostic_plans):
        for uid, reference in source_plan.get('contributor_files', {}).items():
            references.setdefault(uid, []).append(reference)
    # Only path metadata is read here. No target, mapping, annotation, evaluator,
    # or historical performance output is imported or opened during preparation.
    legacy_evaluation = {row['scene_id']: row for row in read(legacy / 'evaluation-manifest.json')['scenes']}
    full_evaluation = {row['scene_id']: row for row in read(full_manifest)['evaluation']}
    sources, scene_rows, pending = [], [], {}
    for sid in SCENES:
        first_source = len(sources)
        binding = plan['bindings'][sid]
        # Do not rewrite formal bindings: their paths are part of the old asset
        # identity. The existing DEV2 mounts provide these compatible paths.
        assets = FrozenSceneAssets.load(binding['spec']['path'], binding['assets']['path'])
        if assets.scene_id != sid or list(assets.classes32) != plan['classes32']:
            raise ValueError('Frozen scene/taxonomy differs from the original plan: ' + sid)
        spec = read(binding['spec']['path'])
        panels = read(legacy / 'scenes' / sid / 'panels.json')
        for source in sorted(assets.sources, key=lambda value: value.candidate_uid):
            sources.append(source_row(assets, source.candidate_uid, 'C0', source.support_ids,
                source.anchor_ids, panels[source.candidate_uid]['ranked_visible_counts'], excluded[sid]))
        baseline = read(spec['b0_output'])
        ranked, missing = b0_visibility(assets, baseline, excluded[sid], cache_roots, references)
        pending[sid] = missing
        for obj in sorted(assets.b0_scene.objects, key=lambda value: value.uid):
            sources.append(source_row(assets, obj.uid, 'B0', obj.members, obj.members,
                                      ranked[obj.uid], excluded[sid], missing=missing))
            metadata = baseline['instances'][str(assets.old_b0_ids[obj.uid])]
            metadata.update(uid=obj.uid, object_uid=obj.uid)
        attach_view_inputs(assets, sources[first_source:], cache_roots, references)
        freeze_json(output / 'scenes' / 'B0' / sid / 'scene.json', baseline)
        historical = read(legacy_evaluation[sid]['condition_outputs']['B_initial']['output_json'])
        freeze_json(output / 'scenes' / 'legacy_B_initial' / sid / 'scene.json', historical)
        freeze_json(output / 'cameras' / (sid + '.json'),
                    json_value({camera.uid: asdict(camera) for camera in assets.cameras}))
        legacy_row, full_row = legacy_evaluation[sid], full_evaluation[sid]
        scene_rows.append(dict(scene_id=sid, gaussian_ply=str(runtime_path(assets.point_cloud_path)),
            sh_degree=assets.sh_degree, sparse_path=str(runtime_path(spec['sparse_path'])),
            images_path=str(runtime_path(spec['images_path'])), cameras_path=f'cameras/{sid}.json',
            report_camera_uids=sorted(excluded[sid])[:4], heldout_camera_uids=sorted(excluded[sid]),
            legacy=dict(gt_npz=str(runtime_path(legacy_row['gt_npz'])),
                        gaussian_to_gt_transform=legacy_row['gaussian_to_gt_transform']),
            full={key: str(runtime_path(full_row[key])) for key in ('mesh_target', 'mesh_mapping', 'official_gt')}))
        print(json.dumps(dict(scene_id=sid, c0_count=len(assets.sources),
            b0_count=len(assets.b0_scene.objects), missing_contributor_views=len(missing))), flush=True)
    c0_count = sum(row['kind'] == 'C0' for row in sources)
    b0_count = sum(row['kind'] == 'B0' for row in sources)
    if c0_count != 374 or b0_count != 29:
        raise ValueError(f'Frozen cohort changed: C0={c0_count}, B0={b0_count}')
    frozen_sources = dict(sources=sources, c0_count=c0_count, b0_count=b0_count,
        excluded_camera_uids={sid: sorted(excluded[sid]) for sid in SCENES},
        heldout_roles=roles, pending_contributor_camera_uids=pending,
        view_selection_complete=not any(pending.values()))
    freeze_json(output / 'knowledge-cards.json', cards(plan['classes32']))
    manifest = dict(arms=['B0', 'legacy_B_initial', *ARMS], c0_count=c0_count, b0_count=b0_count,
        bindings=plan['bindings'], classes32=plan['classes32'], sam_spec=plan['sam_spec'],
        alpha_spec=plan['alpha_spec'], predictions_complete=False, scenes=scene_rows,
        evaluator_path=existing_evaluator(full_manifest, evaluator_path),
        sources_path='sources.json', view_selection_complete=not any(pending.values()),
        view_rule='original positive contributor Gaussian count; all diagnostic H excluded; old camera independence; maximum four')
    if any(pending.values()):
        if (output / 'sources.json').exists() or (output / 'manifest.json').exists():
            raise ValueError('Previously frozen inputs now have missing contributor caches; preserve the frozen files')
        write(output / 'sources.pending.json', json_value(frozen_sources))
        write(output / 'manifest.pending.json', manifest)
        write(output / 'preparation-pending.json', dict(status='pending_contributor_cache',
            pending_contributor_camera_uids=pending, bindings=plan['bindings'],
            cameras_paths={sid: f'cameras/{sid}.json' for sid in SCENES},
            cache_destination=str(output / 'contributors'),
            next_step='Generate only these contributor maps under the existing GPU supervisor, then rerun CPU preparation'))
    else:
        freeze_json(output / 'sources.json', json_value(frozen_sources))
        freeze_json(output / 'manifest.json', manifest)
        if (output / 'preparation-pending.json').exists():
            write(output / 'preparation-pending.json', dict(status='complete', pending_contributor_camera_uids=pending))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--legacy', type=Path, default=LEGACY)
    parser.add_argument('--diagnostics', type=Path, default=DIAGNOSTICS)
    parser.add_argument('--full-manifest', type=Path, default=FULL_MANIFEST)
    parser.add_argument('--evaluator-path', type=Path)
    args = parser.parse_args()
    result = prepare(args.output, legacy=args.legacy, diagnostics=args.diagnostics,
                     full_manifest=args.full_manifest, evaluator_path=args.evaluator_path)
    print(json.dumps(dict(output=str(args.output), c0_count=result['c0_count'],
                          b0_count=result['b0_count'], view_selection_complete=result['view_selection_complete'])))


if __name__ == '__main__':
    main()
