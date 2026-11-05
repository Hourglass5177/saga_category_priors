"""Lift 2-D masks to Gaussians with the *real* contributor renderer.

The earlier approximation projected Gaussian centres into each frame and used a
coarse z-buffer. An audit showed that is not the same measurement: occlusion,
per-pixel winners and sub-pixel coverage all differ, and the difference matters
exactly for the small objects this project cares about.

This tool uses the pipeline's own ``render_with_max_contributor``: every pixel is
attributed to the Gaussian with the largest alpha-blending contribution, so a mask
yields the Gaussians that actually won those pixels. Per-frame mask sets are then
merged by 3-D overlap into object candidates.

    python tools/render_mask_members.py --scene-root <scene> --output <json>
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


def build_args(scene_root: Path):
    from arguments import ModelParams, PipelineParams

    parser = argparse.ArgumentParser()
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parsed = parser.parse_args([])
    values = {}
    values.update(vars(model.extract(parsed)))
    values.update(vars(pipeline.extract(parsed)))
    values.update({
        "sh_degree": 0,  # the reconstructed PLYs carry no f_rest, i.e. degree-0 SH
        # the reconstructions keep their frames beside the sparse model, not in dense/images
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
    return argparse.Namespace(**values)


CLASSES = ("chair", "table", "plant", "flower", "foliage", "tv", "painting", "sofa",
           "cabinet", "bed", "wall", "floor", "ceiling", "person", "socket", "remote",
           "key", "book", "lighting", "switch", "door", "window", "lamp", "speaker",
           "computer", "fan", "refrigerator", "robot", "cup", "vase", "phone", "trash can")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=0, help="0 = every frame that has masks")
    parser.add_argument("--max-mask-area", type=float, default=0.25)
    parser.add_argument("--min-contribution", type=float, default=0.0)
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--merge-overlap", type=float, default=0.5)
    parser.add_argument("--masks-dir", type=Path, default=None,
                        help="override the mask directory (e.g. SAM automatic masks)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from gaussian_renderer import render_with_max_contributor
    from scene import GaussianModel
    from postprocess import _load_cameras

    runtime = build_args(args.scene_root)
    gs_model = GaussianModel(runtime.sh_degree)
    gs_model.load_ply(runtime.point_cloud_path)
    cameras = _load_cameras(runtime)
    bg_color = torch.tensor([1, 1, 1] if runtime.white_background else [0, 0, 0],
                            dtype=torch.float32, device="cuda")
    point_count = int(gs_model.get_xyz.shape[0])

    mask_dir = args.masks_dir if args.masks_dir is not None else Path(runtime.masks_path)
    label_dir = Path(runtime.labels_path)
    selected = []
    for camera in cameras:
        path = mask_dir / f"{camera.image_name}.pt"
        if path.is_file():
            selected.append((camera, path))
    if args.frames:
        stride = max(1, len(selected) // args.frames)
        selected = selected[::stride][: args.frames]

    collected: list[dict] = []
    with torch.no_grad():
        for camera, path in selected:
            render = render_with_max_contributor(camera, gs_model, runtime, bg_color)
            contributor = render["max_contributor"].detach().cpu().numpy()
            contribution = render["max_contribute"].detach().cpu().numpy()
            masks = np.asarray(torch.load(path, map_location="cpu"), dtype=bool)
            label_path = label_dir / path.name
            labels = np.asarray(torch.load(label_path, map_location="cpu")) if label_path.is_file() else np.full(len(masks), -1)
            valid = (contributor >= 0) & (contributor < point_count) & (contribution > args.min_contribution)
            for position, mask in enumerate(masks):
                if mask.shape != contributor.shape:
                    continue
                if float(mask.mean()) > args.max_mask_area:
                    continue
                inside = mask & valid
                if inside.sum() < args.min_support:
                    continue
                members = np.unique(contributor[inside])
                members = members[(members >= 0) & (members < point_count)]
                if len(members) < args.min_support:
                    continue
                label = int(labels[position]) if position < len(labels) else -1
                name = CLASSES[label] if 0 <= label < len(CLASSES) else "object"
                collected.append({"members": members, "class": name, "frame": camera.image_name,
                                  "mask": int(position), "area": round(float(mask.mean()), 5)})

    # merge per-frame mask sets that cover the same Gaussians
    merged: list[dict] = []
    for candidate in sorted(collected, key=lambda item: -len(item["members"])):
        placed = False
        for existing in merged:
            shared = np.intersect1d(candidate["members"], existing["members"]).size
            if shared / max(len(candidate["members"]), 1) >= args.merge_overlap:
                existing["frames"].append(candidate["frame"])
                existing["members"] = np.union1d(existing["members"], candidate["members"])
                placed = True
                break
        if not placed:
            merged.append({"members": candidate["members"], "class": candidate["class"],
                           "frames": [candidate["frame"]],
                           "frame": candidate["frame"], "mask": candidate.get("mask"),
                           "area": candidate.get("area")})

    xyz = gs_model.get_xyz.detach().cpu().numpy()
    payload = {"scene": str(args.scene_root), "frames_used": len(selected),
               "raw_masks": len(collected), "candidates": []}
    for entry in merged:
        points = xyz[entry["members"]]
        low, high = points.min(axis=0), points.max(axis=0)
        payload["candidates"].append({
            "class": entry["class"], "support": int(len(entry["members"])),
            "frames": sorted(set(entry["frames"])),
            "extent": round(float(np.linalg.norm(high - low)), 4),
            "boxes": [low.tolist(), high.tolist()],
            "frame": entry.get("frame"), "mask": entry.get("mask"),
            "area": entry.get("area"),
            "members": [int(v) for v in entry["members"]],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"scene": args.scene_root.name, "frames": len(selected),
                      "raw_masks": len(collected), "candidates": len(merged)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
