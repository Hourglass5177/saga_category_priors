"""Show one ground-truth instance three ways so a human can judge the annotation itself.

The SAM-V comparison produced overlay images that were too washed out to read, and with them
the claim "this lamp mask is a wall patch" could not be checked by eye. This tool renders, for
one instance and the camera that sees it best:

    the dataset photograph  |  the reconstructed image  |  the GT's visible pixels on top

The third panel is what "the ground truth sees here" means: every Gaussian is drawn black
except the instance, so a pixel is white exactly when that instance is the front-most surface.
Putting the dataset photograph first makes it obvious whether a weird mask is a rendering
artifact or a bad annotation.

    python tools/show_gt_instance.py --scene scene0648_01 --instance 31 \
        --saga-root <scannet-saga> --gt outputs/gt --output docs/figures/gtcheck_lamp.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--instance", type=int, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", type=int, default=420)
    args = parser.parse_args()

    import torch
    from PIL import Image, ImageDraw, ImageFont
    from scipy.spatial import cKDTree

    from gaussian_renderer import render
    from postprocess import _load_cameras
    from scene import GaussianModel
    from tools.render_instances import build_args

    root = args.saga_root / args.scene
    gt = np.load(args.gt / f"{args.scene}.npz")
    from category_priors.evaluator import load_ply_xyz

    xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    distance, nearest = cKDTree(gt["coords"]).query(
        xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    labels = np.full(len(xyz), -1, dtype=np.int64)
    labels[mapped] = gt["instance"][np.where(mapped, nearest, 0)[mapped]]
    if not np.any(labels == args.instance):
        raise SystemExit(f"instance {args.instance} has no Gaussians in this reconstruction")

    runtime = build_args(root)
    degree = runtime.sh_degree
    with open(runtime.point_cloud_path, "rb") as handle:
        header = handle.read(4096).decode("latin-1")
    rest = header.count("f_rest_")
    if rest:
        degree = int(round((rest / 3 + 1) ** 0.5)) - 1
    model = GaussianModel(degree)
    model.load_ply(runtime.point_cloud_path)
    cameras = _load_cameras(runtime)

    highlight = np.zeros((len(labels), 3), dtype=np.float32)
    highlight[labels == args.instance] = 1.0
    override = torch.from_numpy(highlight).cuda()

    best_camera, best_pixels, best_mask = None, 0, None
    with torch.no_grad():
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        for camera in cameras:
            mask = render(camera, model, runtime, background, override_color=override)["render"]
            pixels = int((mask[0] > 0.6).sum().item())
            if pixels > best_pixels:
                best_pixels, best_camera = pixels, camera
                best_mask = mask[0].detach().cpu().numpy() > 0.6
        if best_camera is None or best_pixels < 20:
            raise SystemExit("this instance is not visible in any camera")
        photo = render(best_camera, model, runtime, background)["render"]

    def to_array(tensor):
        return (tensor.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    rendered = to_array(photo)
    height, width = best_mask.shape
    rows, cols = np.nonzero(best_mask)
    centre_row, centre_col = int(rows.mean()), int(cols.mean())
    half = max(args.panel // 2, int(max(np.ptp(rows), np.ptp(cols)) * 1.5) // 2)
    top = int(np.clip(centre_row - half, 0, max(height - 2 * half, 0)))
    left = int(np.clip(centre_col - half, 0, max(width - 2 * half, 0)))
    box = (left, top, min(left + 2 * half, width), min(top + 2 * half, height))

    overlay = rendered.copy()
    overlay[best_mask] = (0.75 * overlay[best_mask] + 0.25 * np.array([255, 40, 40])).astype(np.uint8)

    source = None
    image_name = getattr(best_camera, "image_name", None)
    if image_name:
        # the COLMAP camera keeps the name without an extension ("frame-000000")
        folder = root / "fastRecon/dense/sparse/0/images"
        for suffix in ("", ".jpg", ".png", ".JPG"):
            candidate = folder / (Path(image_name).name + suffix)
            if candidate.is_file():
                source = np.asarray(Image.open(candidate).convert("RGB"))
                break

    panels = []
    if source is not None:
        panels.append((source, "数据集原始照片"))
    panels.append((rendered, "重建出来的画面"))
    panels.append((overlay, f"红色 = 真值的可见像素（{int(best_mask.sum())} px）"))

    tiles = [Image.fromarray(array).crop(box).resize((args.panel, args.panel), Image.LANCZOS)
             for array, _ in panels]
    margin, title_height = 10, 42
    strip = Image.new("RGB", (len(tiles) * args.panel + (len(tiles) + 1) * margin,
                              args.panel + title_height + margin + 26), (255, 255, 255))
    draw = ImageDraw.Draw(strip)
    font = ImageFont.truetype(FONT, 20) if Path(FONT).is_file() else ImageFont.load_default()
    small = ImageFont.truetype(FONT, 17) if Path(FONT).is_file() else font
    draw.text((margin, 10), args.title or args.scene, fill=(20, 20, 20), font=font)
    for index, ((_, caption), tile) in enumerate(zip(panels, tiles)):
        x = margin + index * (args.panel + margin)
        strip.paste(tile, (x, title_height))
        draw.text((x + 4, title_height + args.panel + 4), caption, fill=(30, 30, 30), font=small)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    strip.save(args.output)
    print(f"{args.output}  instance {args.instance}: {int(best_mask.sum())} px, "
          f"photo {'yes' if source is not None else 'missing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
