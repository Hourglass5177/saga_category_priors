import copy
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


reconstruct = _module("instance_reconstruction_test", ROOT / "experiments/instance_formation/reconstruct.py")
graphics = _module("original_saga_graphics_test", ROOT / "utils/graphics_utils.py")


@pytest.mark.parametrize("width,height,K", [
    (1296, 968, [[1170.18798828125, 0., 647.75], [0., 1170.18798828125, 483.75], [0., 0., 1.]]),
    (640, 480, [[518., 0., 319.5], [0., 522., 236.75], [0., 0., 1.]])])
def test_original_trainer_projection_matches_stored_camera_centres(width, height, K):
    meta = dict(width=width, height=height, K=K)
    before = copy.deepcopy(meta)
    errors = reconstruct.check_projection(
        graphics.getProjectionMatrix, reconstruct.pixel_center_projection(graphics.getProjectionMatrix), meta)
    assert .499 < errors["original"] < .501
    assert errors["pixel_center"] < 1e-4
    assert meta == before


def test_reconstruction_cannot_drop_measured_principal_point():
    corrected = reconstruct.pixel_center_projection(graphics.getProjectionMatrix)
    with pytest.raises(ValueError, match="measured principal point"):
        corrected(.01, 100., .8, .8, w=640, h=480)
