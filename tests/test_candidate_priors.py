from __future__ import annotations

import numpy as np

from category_priors.candidate_priors import (
    SizePriorRow,
    SizePriorTable,
    shape_features,
    size_score,
    truncated_size_loglik,
)


def _table():
    row = SizePriorRow("cup", "cup", 10, (0.0, -1.0, -2.0), (0.5, 0.5, 0.5), True)
    return SizePriorTable({"cup": row}, np.zeros(3), np.ones(3))


def test_truncated_likelihood_is_finite_and_partial_aware():
    table = _table()
    value, source = truncated_size_loglik([0.1, 0.2, 0.4], table.for_class("cup"))
    assert np.isfinite(value)
    assert source == "cup"


def test_missing_prior_uses_global_fallback():
    table = _table()
    result = size_score([0.1, 0.2, 0.4], table, "remote")
    assert result["available"] is False
    assert result["source"] == "global"
    assert np.isfinite(result["loglik"])


def test_shape_handles_degenerate_values():
    result = shape_features([0.0, 0.0])
    assert result["valid"] is True
    assert result["ratio_mid"] >= 0.0
    assert result["volume_ratio"] >= 0.0
