"""CPU path check on real geometry. This does not train or claim model accuracy."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import time

import torch

from category_priors.joint_instance.data import load_scene
from category_priors.joint_instance.evaluation import freeze_predictions, save_frozen_predictions
from category_priors.joint_instance.model import JointInstanceConfig, JointInstanceModel
from category_priors.joint_instance.observations import ObservationRoleModel
from category_priors.joint_instance.rendering import project_assignments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    scene = load_scene(args.input)
    config = JointInstanceConfig(scene.features.shape[1], 200, num_objects=32,
                                 num_regions=4, hidden_dim=32, iterations=2)
    model = JointInstanceModel(config, ObservationRoleModel()).eval()
    started = time.monotonic()
    with torch.no_grad():
        state = model(scene)
        projection = project_assignments(scene.rays, state.assignment)
        result = freeze_predictions(state, scene_id=scene.scene_id, physical_scene_id=scene.physical_scene_id)
    save_frozen_predictions(result, args.output / "untrained-prediction.npz")
    summary = dict(scope="untrained_full_scene_path_validation_not_performance", scene_id=scene.scene_id,
        config=asdict(config), gaussians=len(scene.xyz), rays=scene.rays.num_rays,
        contributors=len(scene.rays.weight), seconds=time.monotonic()-started,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        finite=bool(torch.isfinite(state.assignment).all()),
        parent_sum_max_error=float((state.assignment.sum(-1)-1).abs().max()),
        region_sum_max_error=float((state.regions.sum(-1)-state.assignment[:, 1:]).abs().max()),
        ray_sum_max_error=float((projection.conservation_mass-1).abs().max()),
        observation_loss=float(state.diagnostics["observation_loss"]),
        geometry_and_features=scene.metadata)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
