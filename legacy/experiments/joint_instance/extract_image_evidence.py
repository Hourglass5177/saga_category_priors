"""One supervised GPU job for the shared frozen evidence of explicit scenes."""
import argparse
from pathlib import Path
import sys
import torch

# SAM is the existing teacher installation; DINOv2 is a frozen public checkpoint.
sys.path.append("/root/autodl-tmp/saga/workspace/saga")
from category_priors.joint_instance.image_features import extract_features, generate_proposals

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--points-per-side", type=int, default=8)
    parser.add_argument("--memory-gib", type=float)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.memory_gib is not None:
        if args.memory_gib <= 0:
            parser.error("--memory-gib must be positive")
        torch.cuda.set_per_process_memory_fraction(args.memory_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    for root in args.evidence_roots:
        extract_features(root / "images", Path("/saga-validation/joint-instance/models/dinov2-small"), root / "features", device="cuda")
        generate_proposals(root / "images", Path("/root/autodl-tmp/saga/workspace/saga/weights/sam_vit_h_4b8939.pth"),
                           root / "proposals", device="cuda", points_per_side=args.points_per_side)
