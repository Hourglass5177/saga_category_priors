"""Lift a fixed common image selection onto every Gaussian using alpha weights."""
import argparse
import json
from pathlib import Path
import torch
from category_priors.joint_instance.data import prepare_scene

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rays-per-view", type=int, default=512)
    parser.add_argument("--renderer", choices=("native", "ewa_reference"), default="native")
    args = parser.parse_args()
    torch.set_num_threads(4)
    selection = json.loads((args.evidence / "selected-views.json").read_text())
    if args.output.exists():
        raise FileExistsError(args.output)
    scene = prepare_scene(selection["scene_root"], args.output, views=len(selection["views"]),
        rays_per_view=args.rays_per_view, dense_features=args.evidence / "features",
        proposal_dir=args.evidence / "proposals", excluded_views=tuple(selection["excluded_views"]), renderer=args.renderer)
    if scene.metadata["views"] != selection["views"]:
        raise ValueError("Prepared evidence views differ from frozen selection")
    print(json.dumps(dict(scene_id=scene.scene_id, points=len(scene.xyz), features=scene.features.shape[1],
                         rays=scene.rays.num_rays, contributors=len(scene.rays.weight),
                         groups=len(scene.observations), output=str(args.output))), flush=True)
