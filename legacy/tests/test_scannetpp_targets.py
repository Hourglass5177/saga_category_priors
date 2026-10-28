import numpy as np
from category_priors.joint_instance.scannetpp_targets import segment_memberships, encode_memberships


def test_unknown_objects_survive_and_ambiguity_does_not_overwrite_or_truncate():
    groups = [dict(id=1, label="wall", segments=[1]), dict(id=2, label="tables", segments=[2, 3]),
              dict(id=3, label="unknown furniture", segments=[3, 4])]
    groups += [dict(id=i, label="table", segments=[3]) for i in range(4, 40)]
    membership, objects, background = segment_memberships(groups, ["table"], {"tables": "table", "table": "table"}, {"wall"})
    ids, offsets, values = encode_memberships(np.array([1, 2, 3, 4, 5, 2]), membership,
                                             np.array([True, True, True, True, True, False]))
    assert ids.tolist() == [0, 1, -1, 2, -1, -1]
    assert objects[1]["class_id"] == -1 and len(objects) == 38
    assert offsets[3] - offsets[2] == 38
    assert set(values[offsets[2]:offsets[3]]) == set(range(1, 39))
    assert background == [1]


def test_official_blank_mapping_is_identity_but_literal_none_is_unknown():
    groups = [dict(id=1, label="table", segments=[1]), dict(id=2, label="excluded", segments=[2])]
    _, objects, _ = segment_memberships(groups, ["table"], {"table": "", "excluded": "None"}, set())
    assert objects[0]["class_id"] == 0
    assert objects[1]["class_id"] == -1
