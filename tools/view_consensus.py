"""Does a candidate look like one mask in many views, or like debris smeared over several?

The earlier attempts scored an instance by how much of its pixels landed inside *any* mask, and
then by how much a single mask covered. Both failed because 50-75 masks per frame overlap: a
strip of wall is covered just as well as a chair. Coverage asks "is there a mask on top of me",
which nearly everything answers yes.

This tool asks the sharper question: does the candidate's own silhouette *coincide* with one
mask, view after view? A complete object aligns with the mask of that object; a fragment aligns
with nothing, because the mask it sits in also covers the rest of the object.

Per view it records the best intersection-over-union against the frame's masks, and per instance

    median_iou  typical alignment quality
    agree       share of views whose best IoU clears --iou
    views       how many views the candidate is visible in

    python tools/view_consensus.py --predictions ../outputs/probe --masks ../amg_masks \
        --scenes ../scratch/dev_space.json --views 8 --output ../outputs/consensus.json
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

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def best_iou(flat_masks: np.ndarray, pixels: np.ndarray) -> float:
    """Largest IoU between the candidate's pixels and any single mask in the frame."""
    if len(pixels) == 0 or not len(flat_masks):
        return 0.0
    inside = flat_masks[:, pixels].sum(axis=1)
    areas = flat_masks.sum(axis=1)
    union = areas + len(pixels) - inside
    iou = inside / np.maximum(union, 1)
    return float(iou.max())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--min-pixels", type=int, default=30)
    parser.add_argument("--iou", type=float, default=0.4,
                        help="a view counts as agreeing when its best IoU clears this")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from gaussian_renderer import render_with_max_contributor
    from postprocess import _load_cameras
    from scene import GaussianModel
    from tools.render_instances import build_args

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    payload = {}
    for scene in scenes:
        root = args.saga_root / scene
        prediction_path = args.predictions / scene / "output.json"
        if not prediction_path.is_file():
            continue
        labels = np.asarray(json.loads(prediction_path.read_text())["point_labels"],
                            dtype=np.int64)
        runtime = build_args(root)
        degree = runtime.sh_degree
        with open(runtime.point_cloud_path, "rb") as handle:
            header = handle.read(4096).decode("latin-1")
        if header.count("f_rest_"):
            degree = int(round((header.count("f_rest_") / 3 + 1) ** 0.5)) - 1
        model = GaussianModel(degree)
        model.load_ply(runtime.point_cloud_path)
        cameras = _load_cameras(runtime)
        step = max(1, len(cameras) // max(args.views, 1))
        chosen = cameras[::step][: args.views]

        ids = [int(value) for value in np.unique(labels) if value >= 0]
        per_view: dict[int, list[float]] = {value: [] for value in ids}
        with torch.no_grad():
            background = torch.zeros(3, dtype=torch.float32, device="cuda")
            for camera in chosen:
                mask_path = args.masks / scene / f"{camera.image_name}.pt"
                if not mask_path.is_file():
                    continue
                stack = np.asarray(torch.load(mask_path, map_location="cpu",
                                              weights_only=False), dtype=bool)
                if stack.shape[1:] != (camera.image_height, camera.image_width):
                    continue
                flat = stack.reshape(len(stack), -1)
                render = render_with_max_contributor(camera, model, runtime, background)
                contributor = render["max_contributor"].detach().cpu().numpy().reshape(-1)
                contribution = render["max_contribute"].detach().cpu().numpy().reshape(-1)
                owned = np.full(len(contributor), -1, dtype=np.int64)
                keep = contribution > 0
                owned[keep] = labels[contributor[keep]]
                for value in ids:
                    pixels = np.flatnonzero(owned == value)
                    if len(pixels) < args.min_pixels:
                        continue
                    per_view[value].append(best_iou(flat, pixels))

        payload[scene] = {}
        for value, scores in per_view.items():
            if not scores:
                continue
            array = np.asarray(scores)
            payload[scene][str(value)] = {
                "median_iou": round(float(np.median(array)), 4),
                "agree": round(float(np.mean(array >= args.iou)), 4),
                "views": len(scores),
                "mean_iou": round(float(array.mean()), 4)}
        print(f"{scene}: {len(payload[scene])} 个候选，{len(chosen)} 视角", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"views": args.views, "iou": args.iou,
                                       "scenes": payload}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"scenes": len(payload)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
