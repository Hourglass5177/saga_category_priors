"""Regressions for camera, sampling and split mistakes in the shared adapter."""
import numpy as np
import pytest

from category_priors.scannetpp_saga import official_training_scene, sample_surface, scaled_camera


def test_each_camera_keeps_its_intrinsics_and_aligned_world_pose():
    pose = np.eye(4)
    pose[:3, 3] = [2, 3, 4]
    first = {"aligned_pose": pose.tolist(), "intrinsic": [[1500, 0, 930], [0, 1440, 735], [0, 0, 1]]}
    second = dict(first, intrinsic=[[1530, 0, 936], [0, 1470, 738], [0, 0, 1]])
    k, w2c = scaled_camera(first, 640, 480)
    k2, _ = scaled_camera(second, 640, 480)
    np.testing.assert_allclose(k, [[500, 0, 310], [0, 480, 245], [0, 0, 1]])
    np.testing.assert_allclose(w2c @ [2, 3, 6, 1], [0, 0, 2, 1])
    assert k2[0, 0] == 510 and k2[0, 2] == 312


def test_surface_sampling_tracks_area_instead_of_vertex_density():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                  [10, 0, 0], [13, 0, 0], [10, 3, 0]], dtype=np.float32)
    f = np.array([[0, 1, 2], [3, 4, 5]])
    p = sample_surface(v, f, 20_000, 7)
    assert .88 < (p[:, 0] > 5).mean() < .92  # nine times the surface area
    assert np.all(p[:, 2] == 0)
    assert np.all(p[:, 1] >= 0)


def test_local_split_name_cannot_admit_official_validation_scene(tmp_path):
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits/nvs_sem_train.txt").write_text("00777c41d4\n")
    official_training_scene(tmp_path, "00777c41d4")
    with pytest.raises(ValueError, match="official"):
        official_training_scene(tmp_path, "00a231a370")
    with pytest.raises(ValueError, match="scene ID"):
        official_training_scene(tmp_path, "../../oops")
