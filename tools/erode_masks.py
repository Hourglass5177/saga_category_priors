"""Shrink SAM masks before they supervise the features.

An AMG mask of a cup usually includes the few millimetres of table it stands on. Training on
that boundary teaches the feature field that the cup *contains* a piece of table, which is
exactly why the measured similarity between a target and its support surface only fell to
0.47 instead of separating properly. Eroding the mask puts the positive pairs strictly
inside the object.

    python tools/erode_masks.py --input ../amg_masks --output ../amg_masks_eroded \
        --pixels 2 --scenes ../scenes_small.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def erode(mask: np.ndarray, pixels: int) -> np.ndarray:
    """4-neighbour erosion, `pixels` times."""
    for _ in range(pixels):
        keep = mask.copy()
        keep[1:, :] &= mask[:-1, :]
        keep[:-1, :] &= mask[1:, :]
        keep[:, 1:] &= mask[:, :-1]
        keep[:, :-1] &= mask[:, 1:]
        mask = keep
    return mask


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pixels", type=int, default=2)
    parser.add_argument("--min-pixels", type=int, default=64,
                        help="drop masks that erosion leaves smaller than this")
    parser.add_argument("--scenes", type=Path, default=None,
                        help='JSON {"scenes": [...]}; default = every scene in --input')
    args = parser.parse_args()

    scenes = (json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
              if args.scenes else sorted(path.name for path in args.input.iterdir()
                                         if path.is_dir()))
    written = kept = dropped = 0
    for scene in scenes:
        source = args.input / scene
        if not source.is_dir():
            continue
        target = args.output / scene
        target.mkdir(parents=True, exist_ok=True)
        for path in sorted(source.glob("*.pt")):
            stack = torch.load(path, map_location="cpu", weights_only=False)
            masks = [erode(np.asarray(item, dtype=bool), args.pixels) for item in stack]
            keep = [mask for mask in masks if int(mask.sum()) >= args.min_pixels]
            dropped += len(masks) - len(keep)
            if not keep:
                continue
            torch.save(torch.from_numpy(np.stack(keep)), target / path.name)
            written += 1
            kept += len(keep)
        print(f"{scene}: {written} frames", flush=True)
    print(json.dumps({"frames": written, "masks": kept, "dropped": dropped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
