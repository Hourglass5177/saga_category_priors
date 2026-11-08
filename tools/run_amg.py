"""Generate class-agnostic masks with SAM's automatic mask generator.

The pipeline's masks come from GroundingDINO + SAM over 32 fixed classes, so an
object outside that vocabulary -- or one the detector simply misses -- never gets a
hypothesis of its own. Measured on the three probe scenes, half of the low-support
objects had no usable mask at all, and the other half were covered by a mask of a
*different* object (a door mask won 98.6% of one target's pixels while producing a
3-D candidate that was the whole door).

This script runs SAM's automatic mask generator on the original frames and writes
masks in the same layout the pipeline uses (``[M, H, W]`` bool tensors named after
the frame), so downstream lifting code does not care where they came from.

    python tools/run_amg.py --scene-root <scene> --frames 24 --output-dir <dir>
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/mnt/data/wly/SAM-V/submodules/sam-hq/checkpoints/sam_vit_h_4b8939.pth"))
    parser.add_argument("--model-type", default="vit_h")
    parser.add_argument("--frames", type=int, default=24, help="0 = every frame")
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--points-per-batch", type=int, default=64,
                        help="points decoded per forward pass; lower it when the GPU is shared")
    parser.add_argument("--pred-iou-thresh", type=float, default=0.86)
    parser.add_argument("--stability-thresh", type=float, default=0.92)
    parser.add_argument("--min-area", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    from PIL import Image
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry[args.model_type](checkpoint=str(args.checkpoint)).cuda()
    generator = SamAutomaticMaskGenerator(
        sam,
        points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_thresh,
        min_mask_region_area=args.min_area,
        crop_n_layers=0,
    )

    image_dir = args.scene_root / "fastRecon/dense/sparse/0/images"
    paths = sorted(image_dir.glob("*.jpg"))
    if not paths:
        paths = sorted(image_dir.glob("*.png"))
    if args.frames:
        stride = max(1, len(paths) // args.frames)
        paths = paths[::stride][: args.frames]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for position, path in enumerate(paths, 1):
        image = np.asarray(Image.open(path).convert("RGB"))
        masks = generator.generate(image)
        if not masks:
            summary.append({"frame": path.stem, "masks": 0})
            continue
        stacked = np.stack([entry["segmentation"] for entry in masks]).astype(bool)
        torch.save(torch.from_numpy(stacked), args.output_dir / f"{path.stem}.pt")
        # SAM's own judgement of each mask; the only quality signal not yet used
        quality = np.array([[float(entry.get("predicted_iou", 0.0)),
                             float(entry.get("stability_score", 0.0))] for entry in masks],
                           dtype=np.float32)
        np.save(args.output_dir / f"{path.stem}.scores.npy", quality)
        summary.append({"frame": path.stem, "masks": int(len(masks)),
                        "quality": [round(float(entry.get("predicted_iou", 0.0)), 4) for entry in masks],
                        "areas": [round(float(entry["segmentation"].mean()), 4) for entry in masks]})
        print(f"[{position}/{len(paths)}] {path.stem}: {len(masks)} masks", flush=True)

    payload = {"scene": str(args.scene_root), "frames": len(paths), "detail": summary,
               "total_masks": int(sum(entry.get("masks", 0) for entry in summary))}
    (args.output_dir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"frames": len(paths), "masks": payload["total_masks"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
