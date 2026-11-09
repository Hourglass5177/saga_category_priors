"""Show the same object as the ground truth, the old features and the new features.

The mid-size gain (5 -> 22 hits over 26 scenes) is the first real improvement this project
has had; a table does not show what it looks like. For one instance and the camera that sees
it best, this renders three panels from the *same* viewpoint and the *same* crop:

    the GT instance  |  what the old features predicted  |  what the new features predict

In panels two and three the highlighted instance is the predicted one that overlaps the GT
most; every other Gaussian is dark. The caption carries the measured IoU, so the picture and
the number cannot drift apart.

    python tools/make_feature_compare.py --scene scene0046_02 --instance 55 \
        --old ../outputs/full/a0 --new ../outputs/amgfeat_a0 --gt ../outputs/gt \
        --saga-root <scannet-saga> --output docs/figures/mid_scene0046_02_55.png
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


def best_overlap(predicted: np.ndarray, own: np.ndarray) -> tuple[int, float]:
    """The predicted instance that overlaps the GT most, and its IoU."""
    ids, counts = np.unique(predicted[own & (predicted >= 0)], return_counts=True)
    if not len(ids):
        return -1, 0.0
    sizes = {int(value): int(count) for value, count in zip(*np.unique(predicted[predicted >= 0],
                                                                     return_counts=True))}
    best_id, best_iou = -1, 0.0
    total = int(own.sum())
    for instance_id, shared in zip(ids.tolist(), counts.tolist()):
        union = total + sizes[int(instance_id)] - shared
        iou = shared / max(union, 1)
        if iou > best_iou:
            best_id, best_iou = int(instance_id), iou
    return best_id, best_iou


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--instance", type=int, required=True)
    parser.add_argument("--old", type=Path, required=True,
                        help="prediction directory of the class-mask features")
    parser.add_argument("--new", type=Path, required=True,
                        help="prediction directory of the AMG-mask features")
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", type=int, default=360)
    parser.add_argument("--crop", type=float, default=1.8,
                        help="crop side as a multiple of the object's pixel extent")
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
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = gt["instance"][np.where(mapped, nearest, 0)[mapped]]
    own = truth == args.instance
    if not own.any():
        raise SystemExit(f"instance {args.instance} has no Gaussians in this reconstruction")

    predicted = {}
    for name in ("old", "new"):
        payload = json.loads((getattr(args, name) / args.scene / "output.json").read_text())
        predicted[name] = np.asarray(payload["point_labels"], dtype=np.int64)
    matched = {name: best_overlap(values, own) for name, values in predicted.items()}

    runtime = build_args(root)
    degree = runtime.sh_degree
    with open(runtime.point_cloud_path, "rb") as handle:
        header = handle.read(4096).decode("latin-1")
    if header.count("f_rest_"):
        degree = int(round((header.count("f_rest_") / 3 + 1) ** 0.5)) - 1
    model = GaussianModel(degree)
    model.load_ply(runtime.point_cloud_path)
    cameras = _load_cameras(runtime)

    def highlight(selection: np.ndarray):
        colours = np.zeros((len(selection), 3), dtype=np.float32)
        colours[selection] = 1.0
        return torch.from_numpy(colours).cuda()

    best_camera, best_pixels, best_mask = None, 0, None
    with torch.no_grad():
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        override = highlight(own)
        for camera in cameras:
            mask = render(camera, model, runtime, background, override_color=override)["render"]
            pixels = int((mask[0] > 0.6).sum().item())
            if pixels > best_pixels:
                best_pixels, best_camera = pixels, camera
                best_mask = mask[0].detach().cpu().numpy() > 0.6
        if best_camera is None or best_pixels < 20:
            raise SystemExit("this instance is not visible in any camera")
        base = render(best_camera, model, runtime, background)["render"]
        masks = {"gt": best_mask}
        for name, (instance_id, _) in matched.items():
            if instance_id < 0:
                masks[name] = np.zeros_like(best_mask)
                continue
            selection = np.zeros(len(truth), dtype=bool)
            selection[predicted[name] == instance_id] = True
            masks[name] = (render(best_camera, model, runtime, background,
                                  override_color=highlight(selection))["render"][0]
                           .detach().cpu().numpy() > 0.6)

    rendered = (base.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    height, width = best_mask.shape
    rows, cols = np.nonzero(best_mask)
    half = max(args.panel // 2, int(max(np.ptp(rows), np.ptp(cols)) * args.crop) // 2)
    centre_row, centre_col = int(rows.mean()), int(cols.mean())
    top = int(np.clip(centre_row - half, 0, max(height - 2 * half, 0)))
    left = int(np.clip(centre_col - half, 0, max(width - 2 * half, 0)))
    box = (left, top, min(left + 2 * half, width), min(top + 2 * half, height))

    captions = [("真值", f"{int(own.sum())} 个高斯")]
    for name, label in (("old", "旧特征（类别掩码）"), ("new", "新特征（SAM 自动掩码）")):
        instance_id, iou = matched[name]
        captions.append((label, "未预测到" if instance_id < 0 else f"IoU {iou:.3f}"))

    tiles = []
    for key in ("gt", "old", "new"):
        overlay = rendered.copy()
        overlay[masks[key]] = (0.65 * overlay[masks[key]]
                               + 0.35 * np.array([255, 40, 40])).astype(np.uint8)
        tiles.append(Image.fromarray(overlay).crop(box)
                     .resize((args.panel, args.panel), Image.LANCZOS))

    margin, title_height, caption_height = 10, 44, 26
    strip = Image.new("RGB", (3 * args.panel + 4 * margin,
                              args.panel + title_height + caption_height + margin),
                      (255, 255, 255))
    draw = ImageDraw.Draw(strip)
    font = ImageFont.truetype(FONT, 20) if Path(FONT).is_file() else ImageFont.load_default()
    small = ImageFont.truetype(FONT, 16) if Path(FONT).is_file() else font
    draw.text((margin, 10), f"{args.scene}  实例 #{args.instance}", fill=(20, 20, 20), font=font)
    for index, ((label, detail), tile) in enumerate(zip(captions, tiles)):
        x = margin + index * (args.panel + margin)
        strip.paste(tile, (x, title_height))
        draw.text((x + 4, title_height + args.panel + 3), label, fill=(30, 30, 30), font=small)
        draw.text((x + 4, title_height + args.panel + 3 + 14), detail,
                  fill=(160, 40, 40), font=small)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    strip.save(args.output)
    print(f"{args.output}  GT {int(own.sum())} 旧 {matched['old'][1]:.3f} 新 {matched['new'][1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
