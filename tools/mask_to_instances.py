"""Turn the pipeline's own 2-D masks into 3-D instance candidates.

The audit of the first half of this project found a split in why low-support
objects are lost: some have near-perfect object-level masks in the existing frames
yet never become instances (the 2-D -> 3-D step fails), while others have no mask
at all. Only the second group needs new masks, so the first group is fixable with
what is already on disk.

This tool lifts every stored mask to Gaussians (verified COLMAP projection plus a
coarse z-buffer for visibility), merges the per-frame sets of the same object by
3-D overlap, and writes them as candidates. Merging into a baseline is left to
`tools/add_branch_candidates.py`-style add-only code so an existing instance is
never rewritten.

    python tools/mask_to_instances.py --scene scene0389_00 --output outputs/masks3d
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--frames", type=int, default=0, help="0 = all frames that have masks")
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--max-mask-area", type=float, default=0.25)
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--merge-overlap", type=float, default=0.3)
    parser.add_argument("--depth-tolerance", type=float, default=0.15)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from tools.mask_vote_score import (block_max, project, qvec_to_rotation, read_cameras,
                                       read_images)
    from category_priors.evaluator import load_ply_xyz

    CLASSES = ("chair", "table", "plant", "flower", "foliage", "tv", "painting", "sofa",
               "cabinet", "bed", "wall", "floor", "ceiling", "person", "socket", "remote",
               "key", "book", "lighting", "switch", "door", "window", "lamp", "speaker",
               "computer", "fan", "refrigerator", "robot", "cup", "vase", "phone", "trash can")

    root = args.saga_root / args.scene
    sparse = root / "fastRecon/dense/sparse/0"
    cameras = read_cameras(sparse / "cameras.txt")
    images = read_images(sparse / "images.txt")
    by_name = {image["name"].split(".")[0]: image for image in images.values()}
    xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    mask_paths = sorted((root / "saga/masks").glob("frame-*.pt"))
    if args.frames:
        stride = max(1, len(mask_paths) // args.frames)
        mask_paths = mask_paths[::stride][: args.frames]

    factor = args.factor
    collected = []           # (gaussian indices, class name, frame)
    used = 0
    for path in mask_paths:
        image = by_name.get(path.stem)
        if image is None:
            continue
        camera = cameras[image["camera"]]
        rotation = qvec_to_rotation(image["q"])
        u, v, depth = project(xyz, rotation, image["t"], camera)
        height, width = camera["h"] // factor, camera["w"] // factor
        cu = np.floor(u / factor).astype(np.int64)
        cv = np.floor(v / factor).astype(np.int64)
        inside = (depth > 0.1) & (cu >= 0) & (cu < width) & (cv >= 0) & (cv < height)
        zbuffer = np.full((height, width), np.inf)
        np.minimum.at(zbuffer, (cv[inside], cu[inside]), depth[inside])
        visible = inside & (depth <= zbuffer[cv.clip(0, height - 1), cu.clip(0, width - 1)]
                            + args.depth_tolerance)
        index = np.flatnonzero(visible)
        cells = np.stack([cv[index], cu[index]], axis=1)
        masks = np.asarray(torch.load(path, map_location="cpu"), dtype=bool)
        labels = np.asarray(torch.load(root / "saga/labels" / path.name, map_location="cpu"))
        for position, mask in enumerate(masks):
            area = float(mask.mean())
            if area > args.max_mask_area:
                continue
            coarse = block_max(mask, factor)
            hit = coarse[cells[:, 0], cells[:, 1]]
            members = index[hit]
            if len(members) < args.min_support:
                continue
            label = int(labels[position]) if position < len(labels) else -1
            name = CLASSES[label] if 0 <= label < len(CLASSES) else "object"
            collected.append({"members": members, "class": name, "frame": path.stem})
        used += 1

    # merge per-frame mask sets that cover the same 3-D region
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
                           "frames": [candidate["frame"]]})

    payload = {"scene": args.scene, "frames_used": used, "raw_masks": len(collected),
               "candidates": []}
    for entry in merged:
        points = xyz[entry["members"]]
        low = points.min(axis=0)
        high = points.max(axis=0)
        payload["candidates"].append({
            "class": entry["class"], "support": int(len(entry["members"])),
            "frames": sorted(set(entry["frames"])),
            "extent": round(float(np.linalg.norm(high - low)), 4),
            "boxes": [low.tolist(), high.tolist()],
            "members": [int(value) for value in entry["members"]],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"scene": args.scene, "frames": used, "candidates": len(merged),
                      "median_support": float(np.median([c["support"] for c in payload["candidates"]]))
                      if payload["candidates"] else 0.0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
