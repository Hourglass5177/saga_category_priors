import json

import numpy as np

from category_priors.category_relations import (
    apply_scene_deltas, group_identities, membership_delta, select_common_views,
)
from category_priors.object_verification.observation import CameraView
from category_priors.prediction_contract import validate_prediction_contract


def geometry():
    return {name: CameraView(name, (0, 0, 1), (x, 0, 0), 1.0)
            for name, x in [('H', -.1), ('v1', 0), ('near', .01), ('v2', .1), ('v3', .2), ('v4', .3), ('v5', .4)]}


def observation(source, view, whole=True):
    return dict(source_uid=source, camera_uid=view, observation_uid=f'{source}/{view}', whole=whole)


def judgements(a, b, views=('v1', 'v2'), relation='same'):
    return [dict(left=a, right=b, camera_uid=v, relation=relation) for v in views]


def test_scene_holdout_is_excluded_before_camera_ranking_and_near_view_is_not_independent():
    names = ['H', 'v1', 'near', 'v2', 'v3', 'v4', 'v5']
    rows = [dict(camera_uid=name, count=100-i) for i, name in enumerate(names)]
    assert select_common_views(rows, geometry(), excluded_views={'H'}) == ['v1', 'v2', 'v3', 'v4']
    assert select_common_views(rows[:3], geometry(), excluded_views={'H'}) == ['v1']


def test_identity_keeps_b0_uid_and_single_view_proposal_but_one_camera_does_not_merge():
    b0, c0, single, repeated = 's:B0:000002', 's:C0:000122', 's:C0:000028', 's:C0:000003'
    observations = [observation(source, view) for source in [b0, c0] for view in ['v1', 'v2']]
    observations += [observation(single, 'v1'), observation(repeated, 'v1')]
    decisions = judgements(b0, c0) + judgements(single, repeated, ['v1', 'v1'])
    result = group_identities([c0, b0, single, repeated], observations, decisions, geometry())
    assert result['source_to_uid'][c0] == b0
    assert result['source_to_uid'][single] == single
    group = next(g for g in result['groups'] if g['uid'] == single)
    assert group['eligible'] and group['status'] == 'single_view'
    # A different source ordering cannot choose a different identity.
    assert result == group_identities([single, repeated, b0, c0], observations, decisions, geometry())
    other_b0 = 's:B0:000003'
    baseline_observations = [observation(source, view) for source in [b0, other_b0] for view in ['v1', 'v2']]
    baseline_result = group_identities([b0, other_b0], baseline_observations,
                                       judgements(b0, other_b0), geometry())
    assert baseline_result['source_to_uid'] == {b0: b0, other_b0: other_b0}


def test_identity_does_not_invent_transitive_merges_or_ignore_observed_separation():
    sources = ['a', 'b', 'c', 'd', 'e']
    observations = [observation(source, view) for source in sources for view in ['v1', 'v2', 'v3']]
    decisions = judgements('a', 'b') + judgements('b', 'c') + judgements('d', 'e')
    decisions += judgements('d', 'e', ['v3'], 'different')
    result = group_identities(sources, observations, decisions, geometry())
    assert result['source_to_uid'] == {u: u for u in sources}
    assert all(g['status'] == 'ambiguous_identity' for g in result['groups'] if g['uid'] in 'abc')
    assert next(d for d in result['decisions'] if d['left'] == 'd')['reason'] == 'different_evidence'
    # Unknown text and unobserved whole masks cannot establish identity.
    result = group_identities(['d', 'e'], [observation('d', 'v1'), observation('e', 'v1', False)],
                              judgements('d', 'e'), geometry())
    assert result['source_to_uid'] == {'d': 'd', 'e': 'e'}


def test_unknown_and_target_external_conflicts_do_not_delete_old_surface_or_add_uncertain_surface():
    old = np.array([0, 1, 2, 3])
    assert membership_delta(old, [1, 4, 5], [1, 2, 5]).tolist() == [0, 1, 3, 4]
    assert old.tolist() == [0, 1, 2, 3]
    assert membership_delta(old, [], []).tolist() == old.tolist()


def test_scene_delta_preserves_identity_and_conflicts_while_retaining_unknown_new_objects():
    baseline = dict(point_labels=[0, 0, 0, 1, 1, -1, -1, -1, -1], instances={
        '0': {'class': 'phone', 'score': .8, 'note': 'preserve'},
        '1': {'class': 'table', 'score': .7},
    })
    before = json.dumps(baseline, sort_keys=True)
    a, b, new = 's:B0:000000', 's:B0:000001', 's:C0:000122'
    proposals = [
        dict(uid=a, confirmed_target=[1, 3, 5, 6], confirmed_external=[1, 2]),
        dict(uid=b, confirmed_target=[2, 5], confirmed_external=[4]),
        dict(uid=new, confirmed_target=[7, 8], confirmed_external=[8], **{'class': None}),
        # A second source for the same object pools evidence, not instances.
        dict(uid=a, confirmed_target=[6], confirmed_external=[], source_uids=['s:C0:000001']),
    ]
    result = apply_scene_deltas(baseline, proposals, scene_id='s')
    payload = result['payload']
    assert payload['point_labels'] == [0, 0, 1, 1, -1, -1, 0, 2, -1]
    assert payload['instances']['0']['object_uid'] == a
    assert payload['instances']['0']['note'] == 'preserve'
    assert payload['instances']['2']['object_uid'] == new
    assert payload['instances']['2']['class'] == 'unknown'
    assert result['objects'][a]['proposed_row_count'] == 2
    assert result['summary']['contested_point_count'] == 2  # old table point 3 and new point 5
    assert result['summary']['unknown_contested_point_count'] == 1
    assert json.dumps(baseline, sort_keys=True) == before
    validate_prediction_contract(np.asarray(payload['point_labels']), payload['instances'])
    json.dumps(result, allow_nan=False)
    assert result == apply_scene_deltas(baseline, list(reversed(proposals)), scene_id='s')
