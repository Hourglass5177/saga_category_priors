"""Render one small object three ways -- photo, ground truth, prediction -- cropped and labelled.

A table of numbers does not show what "the cup was absorbed" means. This tool finds the
camera where a chosen ground-truth instance covers the most pixels, renders the scene
normally, with GT instance colours and with the prediction's colours, crops all three to
that object, and lays them side by side with captions.

The prediction panel highlights the instance that actually swallowed the object, so the
reader sees the same surface in both the GT and prediction panels and can tell that one
is a cup and the other is the table it sits on.

    python tools/make_example_plate.py --scene-root <scene>/ --scene scene0100_00 \
        --gt-json gt.json --pred-json outputs/full/a0/scene0100_00/output.json \
        --target-instance 12 --title "scene0100_00 杯子" --output docs/figures/example_cup.png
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

CAPTION_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
HIGHLIGHT = (1.0, 0.15, 0.15)
MUTED = (0.55, 0.55, 0.58)


def colours_for(labels: np.ndarray, highlight: set[int], others_muted: bool) -> np.ndarray:
    import colorsys

    colours = np.full((len(labels), 3), 0.05, dtype=np.float32)
    for instance_id in np.unique(labels):
        if instance_id <= 0:
            continue
        mask = labels == instance_id
        if int(instance_id) in highlight:
            colours[mask] = np.array(HIGHLIGHT, dtype=np.float32)
        elif others_muted:
            colours[mask] = np.array(MUTED, dtype=np.float32) * (0.6 + 0.4 * ((instance_id % 5) / 5))
        else:
            hue = (float(instance_id) * 0.37) % 1.0
            colours[mask] = np.array(colorsys.hsv_to_rgb(hue, 0.75, 0.95), dtype=np.float32)
    return colours


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gt-json", type=Path, required=True)
    parser.add_argument("--pred-json", type=Path, required=True)
    parser.add_argument("--target-instance", type=int, required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--caption-gt", default="真值：独立实例")
    parser.add_argument("--caption-pred", default="A0：被并入大块")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=420)
    args = parser.parse_args()

    import torch
    from PIL import Image, ImageDraw, ImageFont

    from gaussian_renderer import render
    from postprocess import _load_cameras
    from scene import GaussianModel
    from tools.render_instances import build_args

    runtime = build_args(args.scene_root)
    # the Gaussians carry a spherical-harmonic degree that depends on how the scene was
    # trained, and the model refuses a ply whose f_rest count does not match; read it off
    # the header instead of assuming the runtime default
    degree = runtime.sh_degree
    with open(runtime.point_cloud_path, "rb") as handle:
        header = handle.read(4096).decode("latin-1")
    rest = header.count("f_rest_")
    if rest:
        degree = int(round((rest / 3 + 1) ** 0.5)) - 1
    model = GaussianModel(degree)
    model.load_ply(runtime.point_cloud_path)
    cameras = _load_cameras(runtime)

    gt = np.asarray(json.loads(args.gt_json.read_text(encoding="utf-8"))["point_labels"], dtype=np.int64)
    pred = np.asarray(json.loads(args.pred_json.read_text(encoding="utf-8"))["point_labels"], dtype=np.int64)
    if len(gt) != len(pred):
        raise SystemExit("ground truth and prediction disagree on the number of Gaussians")

    target = args.target_instance
    points = model.get_xyz[torch.from_numpy(np.flatnonzero(gt == target)).cuda()].detach().cpu().numpy()
    if len(points) == 0:
        raise SystemExit(f"instance {target} has no Gaussians")

    # which camera actually shows the object: render a mask per camera and count its pixels.
    # Picking by "share of Gaussians in front of the camera" chose views where the object sat
    # behind a wall or outside the frame, and the crop then failed.
    target_colours = np.zeros((len(gt), 3), dtype=np.float32)
    target_colours[gt == target] = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    target_override = torch.from_numpy(target_colours).cuda()
    best_camera, best_pixels = None, 0
    with torch.no_grad():
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        for camera in cameras:
            mask = render(camera, model, runtime, background, override_color=target_override)["render"]
            pixels = int((mask[0] > 0.6).sum().item())
            if pixels > best_pixels:
                best_pixels, best_camera = pixels, camera
    if best_camera is None or best_pixels < 30:
        raise SystemExit(f"instance {target} is not visible in any camera ({best_pixels} px)")

    with torch.no_grad():
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        photo = render(best_camera, model, runtime, background)["render"]

        gt_highlight = {target}
        absorbed = np.bincount(pred[gt == target][pred[gt == target] >= 0],
                               minlength=int(pred.max()) + 1)
        absorbing = int(absorbed.argmax()) if absorbed.size and absorbed.max() > 0 else -1
        gt_image = render(best_camera, model, runtime, background,
                          override_color=torch.from_numpy(colours_for(gt, gt_highlight, True)).cuda())["render"]
        pred_image = render(best_camera, model, runtime, background,
                            override_color=torch.from_numpy(colours_for(pred, {absorbing}, True)).cuda())["render"]
        mask_image = render(best_camera, model, runtime, background,
                            override_color=torch.from_numpy(colours_for(gt, gt_highlight, True)
                                                            .clip(0, 1)).cuda())["render"]

    def to_array(tensor):
        return (tensor.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    photo_array, gt_array, pred_array = to_array(photo), to_array(gt_image), to_array(pred_image)
    mask = (to_array(mask_image)[:, :, 0] > 200)
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        raise SystemExit("the highlighted instance is not visible")
    height, width = mask.shape
    centre_row, centre_col = int(rows.mean()), int(cols.mean())
    half = max(args.crop_size, int(max(np.ptp(rows), np.ptp(cols)) * 1.6)) // 2
    top = int(np.clip(centre_row - half, 0, max(height - 2 * half, 0)))
    left = int(np.clip(centre_col - half, 0, max(width - 2 * half, 0)))
    box = (left, top, min(left + 2 * half, width), min(top + 2 * half, height))

    panels = [(photo_array, "RGB"), (gt_array, args.caption_gt), (pred_array, args.caption_pred)]
    crops = [Image.fromarray(array).crop(box).resize((args.crop_size, args.crop_size), Image.LANCZOS)
             for array, _ in panels]

    margin, title_height = 10, 46
    strip = Image.new("RGB", (3 * args.crop_size + 4 * margin,
                              args.crop_size + title_height + 3 * margin + 26), (255, 255, 255))
    draw = ImageDraw.Draw(strip)
    font = ImageFont.truetype(CAPTION_FONT, 22) if Path(CAPTION_FONT).is_file() else ImageFont.load_default()
    small = ImageFont.truetype(CAPTION_FONT, 19) if Path(CAPTION_FONT).is_file() else font
    if args.title:
        draw.text((margin, 12), args.title, fill=(20, 20, 20), font=font)
    for index, ((_, caption), crop) in enumerate(zip(panels, crops)):
        x = margin + index * (args.crop_size + margin)
        y = title_height + margin
        strip.paste(crop, (x, y))
        draw.text((x + 6, y + args.crop_size + 6), caption, fill=(30, 30, 30), font=small)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    strip.save(args.output)
    print(f"{args.output}  (target {target}, absorbing prediction {absorbing}, "
          f"highlighted object covers {best_pixels} px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
