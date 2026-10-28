"""One supervised resource probe or one fixed-budget paired arm."""
import argparse
import torch
from category_priors.joint_instance.repair_training import train_pair_arm

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    initialization = parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument("--initialize-from")
    initialization.add_argument("--resume")
    parser.add_argument("--repair-backbone", action="store_true")
    parser.add_argument("--full-image-cache", required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--memory-budget-bytes", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_budget_bytes / torch.cuda.get_device_properties(0).total_memory)
    train_pair_arm(args.manifest, args.output, initialize_from=args.initialize_from, resume=args.resume,
                   repaired=args.repair_backbone, full_image_cache=args.full_image_cache, device="cuda", probe=args.probe)
