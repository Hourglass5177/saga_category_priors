"""One sheet per instance so the numbers can be checked by eye.

Each sheet shows the same frame three ways: the camera-visible ground truth (red),
the SAM-V mask (blue), and both overlaid with the instance's 3-D bounding box
projected in green. The caption carries the numbers, so a failure can be attributed
to the ground truth, the mask, or the lifting instead of being lumped together.

    python tools/gt_review_sheet.py --coverage mask-coverage.json \
        --masks /root/autodl-tmp/outputs/samv/masks --grow /root/autodl-tmp/outputs/grow/grow-masks.json \
        --saga-root ... --gt ... --output-dir /root/autodl-tmp/outputs/review
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from category_priors.evaluator import load_ground_truth_npz  # noqa: E402
from postprocess import _load_cameras  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from tail_recovery import build_args, project, render_map  # noqa: E402


def corners(points: np.ndarray) -> np.ndarray:
    low, high = points.min(0), points.max(0)
    return np.array([[x, y, z] for x in (low[0], high[0])
                     for y in (low[1], high[1]) for z in (low[2], high[2])])


EDGES = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--grow", type=Path, default=None)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from PIL import Image, ImageDraw
    from scipy.spatial import cKDTree

    lift = {}
    if args.grow and args.grow.is_file():
        payload = json.loads(args.grow.read_text(encoding="utf-8"))
        lift = {(row["scene"], row["instance"]): row for row in payload["rows"]
                if row.get("status") == "ok"}

    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    rows = coverage["rows"]
    if args.limit:
        rows = rows[: args.limit]
    by_scene = {}
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for scene, items in by_scene.items():
        scene_root = args.saga_root / scene
        argv = build_args(scene_root)
        cameras = {camera.image_name: camera for camera in _load_cameras(argv)}
        gs_model = GaussianModel(0)
        gs_model.load_ply(str(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"))
        for value in vars(gs_model).values():
            if isinstance(value, torch.Tensor) and value.is_leaf:
                value.requires_grad_(False)
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        xyz = gs_model.get_xyz.detach().cpu().numpy()
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        vertex_tree = cKDTree(coords)
        distance, nearest = vertex_tree.query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        gaussian_gt = np.zeros(len(xyz), dtype=np.int64)
        gaussian_gt[mapped] = ground.instance[nearest[mapped]]

        for item in items:
            mask_path = args.masks / f"{scene}__{item['instance']}.npz"
            if not mask_path.is_file():
                continue
            mine = np.flatnonzero(gaussian_gt == item["instance"])
            if len(mine) < 5:
                continue
            payload = np.load(mask_path, allow_pickle=True)
            frames = [str(name) for name in payload["frames"]]
            masks = payload["masks"]
            best = None
            for name, mask in zip(frames, masks):
                camera = cameras.get(name)
                if camera is None:
                    continue
                contributor, usable = render_map(camera, gs_model, argv, background)
                visible = usable & np.isin(contributor, mine)
                count = int(visible.sum())
                if best is None or count > best[0]:
                    best = (count, camera, visible, mask)
            if best is None or best[0] < 20:
                continue
            count, camera, visible, mask = best
            rgb = np.clip(camera.original_image.detach().permute(1, 2, 0).cpu().numpy() * 255.0,
                          0, 255).round().astype(np.uint8)
            intersection = float((mask & visible).sum())
            union = float((mask | visible).sum())
            iou = intersection / max(union, 1.0)

            panels = []
            for mode in ("gt", "mask", "both"):
                canvas = rgb.astype(np.float32).copy()
                if mode in ("gt", "both"):
                    canvas[visible] = 0.5 * canvas[visible] + 0.5 * np.array([255, 40, 40], dtype=np.float32)
                if mode in ("mask", "both"):
                    canvas[mask] = 0.5 * canvas[mask] + 0.5 * np.array([40, 120, 255], dtype=np.float32)
                image = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
                draw = ImageDraw.Draw(image)
                if mode == "both":
                    box = corners(xyz[mine])
                    bx, by, bfront = project(camera, box)
                    if bfront.all():
                        for start, end in EDGES:
                            draw.line([(bx[start], by[start]), (bx[end], by[end])], fill=(0, 220, 60), width=2)
                panels.append(image)
            lifted = lift.get((scene, item["instance"]), {})
            caption = (f"{scene} {item['class_name']} #{item['instance']}  sup={item['support']}  "
                       f"visible={count}  mask={int(mask.sum())}  2D IoU={iou:.3f}  "
                       f"3D IoU={lifted.get('iou', 'n/a')}")
            width = sum(panel.width for panel in panels) + 20
            height = max(panel.height for panel in panels) + 28
            sheet = Image.new("RGB", (width, height), (16, 16, 16))
            offset = 0
            for panel in panels:
                sheet.paste(panel, (offset, 24))
                offset += panel.width + 10
            ImageDraw.Draw(sheet).text((6, 6), caption, fill=(255, 255, 255))
            name = f"{scene}__{item['instance']}.png"
            sheet.save(args.output_dir / name)
            written.append(name)
        print(f"{scene}: {len(items)}", flush=True)
    print(json.dumps({"sheets": len(written), "dir": str(args.output_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
