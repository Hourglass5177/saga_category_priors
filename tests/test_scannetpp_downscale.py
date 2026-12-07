import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import scannetpp_downscale_scenes as ds  # noqa: E402


def test_pinhole_line_scales_size_focal_and_principal_point():
    line = "1 PINHOLE 1920 1440 1420.5 1420.5 954.25 725.0\n"
    parts = ds.scale_camera_line(line, 0.5).split()
    assert parts[:4] == ["1", "PINHOLE", "960", "720"]
    assert [float(p) for p in parts[4:]] == [710.25, 710.25, 477.125, 362.5]


def test_comments_pass_through_and_other_models_rejected():
    assert ds.scale_camera_line("# CAMERA_ID, MODEL\n", 0.5) == "# CAMERA_ID, MODEL\n"
    with pytest.raises(ValueError):
        ds.scale_camera_line("1 OPENCV 1920 1440 1 1 1 1 0 0 0 0\n", 0.5)
