"""Run the original SAGA trainer with ScanNet integer pixel-centre intrinsics.

Only the Python projection boundary changes. The stored camera calibration,
original trainer, CUDA rasterizer and historical environment stay unchanged.
"""
from __future__ import annotations

import argparse
from functools import wraps
import hashlib
import json
from pathlib import Path
import runpy
import sys


def pixel_center_projection(original):
    @wraps(original)
    def projection(znear, zfar, fovX, fovY, w=None, h=None, cx=None, cy=None,
                   allow_principle_point_shift=True):
        if cx is None or cy is None or not allow_principle_point_shift:
            raise ValueError("ScanNet reconstruction requires the measured principal point")
        # Original ndc2Pix maps NDC to integer indices with a -0.5 offset.
        return original(znear, zfar, fovX, fovY, w=w, h=h, cx=cx + .5, cy=cy + .5,
                        allow_principle_point_shift=True)
    return projection


def check_projection(original, corrected, meta):
    import math
    import torch

    K = torch.tensor(meta["K"], dtype=torch.float64)
    width, height = meta["width"], meta["height"]
    params = dict(znear=.01, zfar=100., fovX=2 * math.atan(width / (2 * K[0, 0])),
                  fovY=2 * math.atan(height / (2 * K[1, 1])), w=width, h=height,
                  cx=float(K[0, 2]), cy=float(K[1, 2]))
    xyz = torch.tensor([[0., 0., 2.], [.1, -.1, 1.], [-.2, .15, 3.]], dtype=torch.float64)
    expected = xyz @ K.T
    expected = expected[:, :2] / expected[:, 2:]
    points = torch.cat((xyz, torch.ones((len(xyz), 1), dtype=torch.float64)), dim=1)
    errors = {}
    for name, function in (("original", original), ("pixel_center", corrected)):
        clip = points @ function(**params).double().T
        ndc = clip[:, :2] / clip[:, 3:]
        pixels = ((ndc + 1) * torch.tensor([width, height]) - 1) / 2
        errors[name] = float((pixels - expected).abs().max())
    if errors["pixel_center"] > 1e-3:
        raise ValueError(f"Original rasterizer projection disagrees with RGB-D K: {errors}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saga-source", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true",
                        help="Import the real trainer and check CPU projection without initializing CUDA")
    args, forwarded = parser.parse_known_args()
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    source = args.saga_source.resolve()
    trainer = source / "train_scene.py"
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    meta = json.loads(args.scene_manifest.read_text())
    if "--resolution" in forwarded:
        if forwarded[forwarded.index("--resolution") + 1] != "1":
            raise ValueError("Use --resolution 1 to retain the measured ScanNet intrinsics")
    elif "-r" in forwarded:
        if forwarded[forwarded.index("-r") + 1] != "1":
            raise ValueError("Use -r 1 to retain the measured ScanNet intrinsics")
    else:
        forwarded += ["--resolution", "1"]
    if "--allow_principle_point_shift" not in forwarded:
        forwarded += ["--allow_principle_point_shift"]
    sys.path.insert(0, str(source))
    import utils.graphics_utils as graphics
    original = graphics.getProjectionMatrix
    graphics.getProjectionMatrix = pixel_center_projection(original)
    projection = check_projection(original, graphics.getProjectionMatrix, meta)
    if args.check_only:
        runpy.run_path(str(trainer), run_name="saga_reconstruction_import_check")
        import torch
        if torch.cuda.is_initialized():
            raise RuntimeError("The CPU check unexpectedly initialized CUDA")
        print(json.dumps(dict(scene_id=meta["scene_id"], python=sys.version, torch=torch.__version__,
                              cuda_build=torch.version.cuda, cuda_initialized=False,
                              trainer=str(trainer), trainer_sha256=hashlib.sha256(trainer.read_bytes()).hexdigest(),
                              frames=len(meta["frames"]), projection_error_pixels=projection,
                              stored_intrinsics_modified=False), indent=2))
        return
    if meta.get("gaussian_ply") and Path(meta["gaussian_ply"]).exists() and "--start_checkpoint" not in forwarded:
        raise FileExistsError("A completed Gaussian reconstruction already exists; use a separate output or resume explicitly")
    sys.argv = [str(trainer), *forwarded]
    runpy.run_path(str(trainer), run_name="__main__")


if __name__ == "__main__":
    main()
