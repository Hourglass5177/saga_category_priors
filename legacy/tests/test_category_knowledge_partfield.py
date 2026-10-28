import subprocess
import sys

import numpy as np
import pytest

from category_priors.category_knowledge.partfield import (
    context_indices, extract_file, normalize_for_partfield, query_chunks, read_input)


def test_row_ids_zero_duplicate_coordinates_and_owner_survive(tmp_path):
    path = tmp_path / "scene.npz"
    xyz = np.array([[1, 2, 3], [0, 0, 0], [1, 2, 3]], np.float64)
    original = np.array([99, 0, 7])
    owner = np.array([1, -1, 0])
    np.savez(path, xyz=xyz, original_ids=original, current_owner=owner, boundary_labels=[[8, -1], [8, 3], [20, 9]])
    arrays = read_input(path)
    np.testing.assert_array_equal(arrays["xyz"], xyz)
    np.testing.assert_array_equal(arrays["original_ids"], original)
    np.testing.assert_array_equal(arrays["current_owner"], owner)
    np.testing.assert_array_equal(arrays["boundary_labels"], [[8, -1], [8, 3], [20, 9]])
    assert arrays["xyz"].dtype == np.float64


def test_duplicate_ids_rejected_even_when_coordinates_valid(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, xyz=np.eye(3), original_ids=[0, 1, 1])
    with pytest.raises(ValueError, match="must not repeat"):
        read_input(path)


def test_official_normalization_is_sidecar_only():
    xyz = np.array([[2, 4, 6], [6, 6, 6]], np.float64)
    original = xyz.copy()
    normalized, sidecar = normalize_for_partfield(xyz)
    np.testing.assert_array_equal(xyz, original)
    assert normalized.max() == pytest.approx(.9)
    assert normalized.min() == pytest.approx(-.9)
    np.testing.assert_allclose(normalized * sidecar["scale"] + sidecar["center"], xyz, atol=1e-6)


def test_queries_cover_every_row_once_for_any_chunk_size():
    normalized = np.arange(33, dtype=np.float32).reshape(11, 3)
    visited = []

    def exact_query(rows):
        visited.extend(rows[:, 0].tolist())
        return np.repeat(rows[:, :1], 448, axis=1)

    for chunk in (1, 4, 30):
        visited.clear()
        result = query_chunks(normalized, chunk, exact_query)
        assert visited == normalized[:, 0].tolist()
        np.testing.assert_array_equal(result[:, 0], normalized[:, 0])
    selected = context_indices(11, 4, seed=7)
    assert len(selected) == len(np.unique(selected)) == 4
    np.testing.assert_array_equal(selected, context_indices(11, 4, seed=7))
    np.testing.assert_array_equal(context_indices(3, 10), np.arange(3))


def test_missing_checkpoint_cannot_produce_fake_features(tmp_path):
    path = tmp_path / "points.npz"
    np.savez(path, xyz=np.eye(3), original_ids=[3, 0, 8])
    with pytest.raises(FileNotFoundError, match="checkpoint is missing"):
        extract_file({"input": str(path), "output": str(tmp_path / "output.npz"),
                      "checkpoint": str(tmp_path / "missing.ckpt"), "source_root": str(tmp_path)})
    assert not (tmp_path / "output.npz").exists()


def test_cpu_import_does_not_load_torch_or_upstream_partfield():
    result = subprocess.run([sys.executable, "-c", "import sys; import category_priors.category_knowledge.partfield; assert 'torch' not in sys.modules; assert 'partfield' not in sys.modules"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
