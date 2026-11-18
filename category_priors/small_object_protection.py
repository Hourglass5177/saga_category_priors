"""Support-gated protection for small object clusters.

The teacher baseline merges `other_classes` clusters before two global filters:
`filter3d` (KNN majority) and `filter_num` (<10 points -> background).
Small objects are exactly the clusters killed by the second filter.  This
module only marks clusters whose support is in [min_support, max_support]; it
does not read GT, AP results, or the canonical lab output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class ProtectedCluster:
    instance_id: int
    support: int
    selected: bool


def _as_long_tensor(labels: torch.Tensor) -> torch.Tensor:
    if not isinstance(labels, torch.Tensor):
        labels = torch.as_tensor(labels)
    if labels.ndim != 1:
        raise ValueError("merged_partition must be one-dimensional")
    return labels.to(dtype=torch.long)


def protected_clusters(
    merged_partition: torch.Tensor,
    protected_ids: Iterable[int],
    min_support: int = 5,
    max_support: int = 9,
) -> list[ProtectedCluster]:
    """Return support and selection state for each candidate id."""

    if min_support < 1:
        raise ValueError("min_support must be >= 1")
    if max_support < min_support:
        raise ValueError("max_support must be >= min_support")

    labels = _as_long_tensor(merged_partition)
    max_id = int(labels.max().item()) if labels.numel() else -1
    counts = torch.bincount(
        labels[labels >= 0], minlength=max(max_id + 1, 0)
    )
    result: list[ProtectedCluster] = []
    for raw_id in protected_ids:
        instance_id = int(raw_id)
        support = int(counts[instance_id].item()) if 0 <= instance_id < len(counts) else 0
        selected = min_support <= support <= max_support
        result.append(ProtectedCluster(instance_id, support, selected))
    return result


def protected_small_mask(
    merged_partition: torch.Tensor,
    protected_ids: Iterable[int],
    min_support: int = 5,
    max_support: int = 9,
) -> torch.Tensor:
    """Boolean point mask for protected 5-9 point small-object clusters."""

    labels = _as_long_tensor(merged_partition)
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for row in protected_clusters(labels, protected_ids, min_support, max_support):
        if row.selected:
            mask |= labels == row.instance_id
    return mask


def protected_id_mask(
    merged_partition: torch.Tensor,
    protected_ids: Iterable[int],
) -> torch.Tensor:
    """Boolean mask for explicit instance ids (used by prior-scored arms)."""
    labels = _as_long_tensor(merged_partition)
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for instance_id in protected_ids:
        mask |= labels == int(instance_id)
    return mask


def protection_summary(
    merged_partition: torch.Tensor,
    protected_ids: Iterable[int],
    min_support: int = 5,
    max_support: int = 9,
) -> dict:
    rows = protected_clusters(merged_partition, protected_ids, min_support, max_support)
    selected = [row for row in rows if row.selected]
    return {
        "min_support": int(min_support),
        "max_support": int(max_support),
        "candidate_ids": [row.instance_id for row in rows],
        "protected_ids": [row.instance_id for row in selected],
        "support_by_id": {str(row.instance_id): row.support for row in rows},
        "protected_point_count": int(
            sum(row.support for row in selected)
        ),
        "candidate_point_count": int(sum(row.support for row in rows)),
    }


__all__ = [
    "ProtectedCluster",
    "protected_clusters",
    "protected_small_mask",
    "protected_id_mask",
    "protection_summary",
]
