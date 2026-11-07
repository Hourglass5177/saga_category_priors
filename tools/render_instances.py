"""Render an instance partition so the 3-D result can actually be looked at.

Numbers alone do not settle whether a partition is right: a split can raise or lower
IoU while visibly cutting an object in half, and an added instance can be a plausible
object or a smear on the floor. This renders the scene from several cameras with every
Gaussian coloured by its instance id (background dark, new instances highlighted), so
the recovered regions can be inspected directly.

    python tools/render_instances.py --scene scene0100_00 \
        --output-json /path/to/rec/m1/scene0100_00/output.json --frames 4 \
        --out-dir outputs/views
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


PALETTE = np.array([
    [0.85, 0.20, 0.20], [0.20, 0.65, 0.85], [0.30, 0.80, 0.30], [0.95, 0.70, 0.15],
    [0.65, 0.35, 0.85], [0.15, 0.85, 0.75], [0.90, 0.45, 0.65], [0.55, 0.55, 0.20],
    [0.35, 0.45, 0.90], [0.80, 0.55, 0.30], [0.45, 0.80, 0.55], [0.70, 0.30, 0.45],
], dtype=np.float32)


def build_args(scene_root: Path):
    import argparse as ap

    from arguments import ModelParams, PipelineParams

    parser = ap.ArgumentParser()
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parsed = parser.parse_args([])
    values = {}
    values.update(vars(model.extract(parsed)))
    values.update(vars(pipeline.extract(parsed)))
    values.update({
        "sh_degree": 0,
        "images_path": str(scene_root / "fastRecon/dense/sparse/0/images"),
        "sparse_path": str(scene_root / "fastRecon/dense/sparse/0"),
        "point_cloud_path": str(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"),
        "contrastive_feature_point_cloud_path": str(scene_root / "saga/contrastive_feature_point_cloud.ply"),
        "scale_gate_path": str(scene_root / "saga/scale_gate.pt"),
        "masks_path": str(scene_root / "saga/masks"),
        "labels_path": str(scene_root / "saga/labels"),
        "white_background": False,
        "data_device": "cuda",
        "resolution_scales": [1.0],
    })
    return ap.Namespace(**values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--baseline-json", type=Path, default=None,
                        help="when given, instances absent from the baseline are drawn in magenta")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import json

    import torch
    from PIL import Image

    from gaussian_renderer import render
    from postprocess import _load_cameras
    from scene import GaussianModel
    import colorsys

    runtime = build_args(args.scene_root)
    # a scene's spherical-harmonic degree depends on how it was trained; the model rejects a
    # ply whose f_rest count disagrees, so read the degree from the header instead of assuming
    degree = runtime.sh_degree
    with open(runtime.point_cloud_path, "rb") as handle:
        header = handle.read(4096).decode("latin-1")
    rest = header.count("f_rest_")
    if rest:
        degree = int(round((rest / 3 + 1) ** 0.5)) - 1
    model = GaussianModel(degree)
    model.load_ply(runtime.point_cloud_path)
    cameras = _load_cameras(runtime)

    payload = json.loads(args.output_json.read_text(encoding="utf-8"))
    labels = np.asarray(payload["point_labels"], dtype=np.int64)
    baseline_ids = set()
    if args.baseline_json is not None and args.baseline_json.is_file():
        baseline = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        baseline_ids = {int(key) for key in baseline["instances"]}

    colours = np.full((len(labels), 3), 0.06, dtype=np.float32)
    for instance_id in sorted(set(labels.tolist())):
        if instance_id < 0:
            continue
        if baseline_ids and instance_id not in baseline_ids:
            colours[labels == instance_id] = np.array([1.0, 0.1, 1.0], dtype=np.float32)
            continue
        hue = (instance_id * 0.37) % 1.0
        colours[labels == instance_id] = np.array(colorsys.hsv_to_rgb(hue, 0.75, 0.95),
                                                  dtype=np.float32)

    override = torch.from_numpy(colours).cuda()
    selection = cameras if args.frames <= 0 else cameras[:: max(1, len(cameras) // args.frames)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for index, camera in enumerate(selection[: args.frames]):
            background = torch.zeros(3, dtype=torch.float32, device="cuda")
            image = render(camera, model, runtime, background, override_color=override)["render"]
            array = (image.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            target = args.out_dir / f"{args.scene}_view{index:02d}.png"
            Image.fromarray(array).save(target)
            print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
