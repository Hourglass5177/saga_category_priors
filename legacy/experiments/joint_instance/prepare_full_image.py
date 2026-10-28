"""Prepare authorized training-only full-image statistics on CPU."""
import argparse
import torch
from category_priors.joint_instance.full_image import prepare_full_image_cache

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare_full_image_cache(args.input, args.evidence, args.output)
