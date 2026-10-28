"""CPU ScanNet++ annotation adaptation; shared inputs stay read-only."""
import json
from pathlib import Path
import torch
from category_priors.joint_instance.scannetpp_targets import prepare_scannetpp_targets

if __name__ == "__main__":
    torch.set_num_threads(4)
    root = Path("/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017")
    for sid in ("00777c41d4", "00a231a370"):
        result = prepare_scannetpp_targets(root/"scenes"/sid, root/"targets")
        print(json.dumps({key: result[key] for key in ("scene_id", "foreground_objects", "unknown_class_objects",
            "ambiguous_gaussians", "no_reconstructed_member_ids", "minimum_object_slots", "learning_ready")}), flush=True)
