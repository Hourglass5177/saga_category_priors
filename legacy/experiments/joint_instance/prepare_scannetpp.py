"""Link two official training scenes to the existing reconstruction layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from category_priors.scannetpp_saga import prepare_shared_training_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, default=Path("/home/hust/scannetpp_batch"))
    parser.add_argument("--output-root", type=Path, default=Path("/mnt/data/3dgs-research/scannetpp"))
    parser.add_argument("--scene-ids", nargs="+", default=["00777c41d4", "00a231a370"])
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--initial-points", type=int, default=100_000)
    args = parser.parse_args()
    for scene_id in dict.fromkeys(args.scene_ids):
        result = prepare_shared_training_scene(args.batch_root, args.output_root, scene_id,
                    max_frames=args.max_frames, initial_points=args.initial_points)
        print(json.dumps({"scene_id": scene_id,
                          "scene_root": str(args.output_root / scene_id),
                          "images": result["frame_selection"]["selected_valid_frames"],
                          "initial_points": result["initial_point_cloud"]["vertices"],
                          "raw_annotation_groups": result["annotations"]["raw_groups"],
                          "checks": result["checks"], "source_copies": 0}), flush=True)


if __name__ == "__main__":
    main()
