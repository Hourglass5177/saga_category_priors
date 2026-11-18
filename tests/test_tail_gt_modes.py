import json
from pathlib import Path

import numpy as np

from tools.make_tail_gt import select_instances


def test_support_large_is_complement_of_small():
    counts = {1: 10, 2: 1500, 3: 5000}
    keep = select_instances("support-large", counts, np.array([], dtype=np.int64),
                            np.array([1, 2, 3]), support=1500, tail_ids=set())
    assert keep == {2, 3}


def test_class_head_keeps_non_tail_instances():
    semantic = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    instance = np.array([1, 1, 2, 2, 3, 3], dtype=np.int64)
    keep = select_instances("class-head", {}, semantic, instance, support=0,
                            tail_ids={1})
    assert keep == {1, 3}


def test_reference_contract_has_b0_b1_and_profiles():
    payload = json.loads((Path(__file__).resolve().parents[1] /
                          "configs/baseline/reference.json").read_text(encoding="utf-8"))
    assert set(payload["profiles"]) == {"historical10", "official9"}
    assert payload["reference"]["B0"]["map_50_95"] == 0.048225
    assert payload["reference"]["B1"]["map_50_95"] == 0.05616
    assert payload["protocol"] == "ScanNet200-SAGA20"


def test_fivefold_contract_covers_48_scenes_once():
    payload = json.loads((Path(__file__).resolve().parents[1] /
                          "configs/baseline/phase1-folds5.json").read_text(encoding="utf-8"))
    folds = payload["folds"]
    assert len(folds) == 5
    seen = [scene for values in folds.values() for scene in values]
    assert len(seen) == 48
    assert len(set(seen)) == 48
