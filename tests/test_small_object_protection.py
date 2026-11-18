from __future__ import annotations

import torch

from category_priors.small_object_protection import (
    protected_clusters,
    protected_small_mask,
    protection_summary,
)


def test_support_boundaries_and_no_gt_dependency():
    labels = torch.tensor([0] * 4 + [1] * 5 + [2] * 9 + [3] * 10 + [4] * 3)
    rows = {row.instance_id: row for row in protected_clusters(labels, [0, 1, 2, 3, 4])}
    assert rows[0].support == 4 and not rows[0].selected
    assert rows[1].support == 5 and rows[1].selected
    assert rows[2].support == 9 and rows[2].selected
    assert rows[3].support == 10 and not rows[3].selected
    assert rows[4].support == 3 and not rows[4].selected


def test_mask_only_contains_protected_members():
    labels = torch.tensor([0] * 6 + [1] * 10 + [2] * 3 + [-1] * 2)
    mask = protected_small_mask(labels, [0, 1, 2], 5, 9)
    assert mask.tolist() == [True] * 6 + [False] * 10 + [False] * 3 + [False] * 2


def test_summary_counts():
    labels = torch.tensor([0] * 6 + [1] * 4 + [2] * 9)
    summary = protection_summary(labels, [0, 1, 2], 5, 9)
    assert summary["protected_ids"] == [0, 2]
    assert summary["protected_point_count"] == 15
    assert summary["candidate_point_count"] == 19
    assert summary["support_by_id"] == {"0": 6, "1": 4, "2": 9}


def test_no_ids_is_noop():
    labels = torch.tensor([0] * 6)
    mask = protected_small_mask(labels, [])
    assert not mask.any()


def test_invalid_support_range_rejected():
    labels = torch.tensor([0])
    try:
        protected_small_mask(labels, [0], 9, 5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
