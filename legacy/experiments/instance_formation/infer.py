"""Stream every view, update complete Gaussian membership, export predictions."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from category_priors.instance_formation.data import load_scene_views, taxonomy
from category_priors.instance_formation.gaussians import GaussianState
from category_priors.instance_formation.inference import SceneInference
from category_priors.instance_formation.training import move_views
from category_priors.joint_instance.evaluation import FrozenPredictions, save_frozen_predictions, export_scannet200
from experiments.instance_formation.train import (build_model, add_generation_arguments, configure_generation,
                                                  apply_knowledge_intervention)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstreams", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--geometry-checkpoint", type=Path)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape-bank", type=Path)
    parser.add_argument("--category-only", action="store_true")
    parser.add_argument("--metric-priors", type=Path)
    parser.add_argument("--knowledge-mode", choices=("correct", "agnostic", "shuffled"), default="correct")
    parser.add_argument("--knowledge-seed", type=int, default=20261026)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--storage-device", default="cpu")
    parser.add_argument("--pixel-stride", type=int, default=1)
    parser.add_argument("--pixel-chunk-size", type=int, default=16384)
    parser.add_argument("--gaussian-chunk-size", type=int, default=16384)
    parser.add_argument("--long-side", type=int, default=512)
    parser.add_argument("--mesh-mapping", type=Path)
    parser.add_argument("--unobserved", choices=("decode", "unknown"), default="decode")
    parser.add_argument("--export-objectgs", action="store_true")
    parser.add_argument("--objectgs-image-size", type=int, default=128)
    add_generation_arguments(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    classes = taxonomy()["class_names"]
    model = build_model(args, classes).eval()
    backend = configure_generation(model, args)
    saved = {}
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        loaded = model.load_state_dict(saved["model"], strict=False)
        unused = [key for key in loaded.unexpected_keys if not key.startswith("feedback_refinement.")]
        if unused:
            raise ValueError(f"Checkpoint modules are absent from this model: {unused[:5]}; "
                             "supply the matching category/shape-bank configuration")
    apply_knowledge_intervention(model, args)
    model.eval()
    views, meta = load_scene_views(args.scene, annotations=False, long_side=args.long_side)
    views = move_views(views, args.device)
    geometry_path = args.geometry_checkpoint
    if geometry_path is None and saved.get("geometry_directory"):
        directories = [args.checkpoint.resolve().parent / "geometry", Path(saved["geometry_directory"])]
        geometry_path = next((directory / meta["scene_id"] / "checkpoint.pt" for directory in directories
                              if (directory / meta["scene_id"] / "checkpoint.pt").is_file()), None)
    if geometry_path is not None:
        geometry = torch.load(geometry_path, map_location=args.device, weights_only=False)
        state = GaussianState(**geometry["gaussians"]).requires_grad_(False)
    else:
        state = GaussianState.from_ply(meta["gaussian_ply"], device=args.device)
    runner = SceneInference(model, state, pixel_stride=args.pixel_stride,
                            pixel_chunk_size=args.pixel_chunk_size,
                            gaussian_chunk_size=args.gaussian_chunk_size,
                            storage_device=args.storage_device)
    runner.perceive(views, classes)
    feedback_rounds = []
    if backend is not None:
        feedback_rounds = runner.alternate(
            views, backend, model.feedback, rounds=args.feedback_rounds, size=args.feedback_size,
            progress=lambda iteration, stage: print(json.dumps(dict(round=iteration, stage=stage)), flush=True))
    result = runner.decode(unobserved=args.unobserved)
    geometry_ply = Path(meta["gaussian_ply"])
    if geometry_path is not None:
        geometry_ply = args.output / f"{meta['scene_id']}-geometry.ply"
        state.save_ply(geometry_ply)
    if args.export_objectgs:
        runner.export_objectgs_teacher(views, args.output / "objectgs_teacher", size=args.objectgs_image_size)
    frozen = FrozenPredictions(result.owners, result.class_ids, result.instance_scores,
                               meta["scene_id"], meta["physical_scene_id"])
    save_frozen_predictions(frozen, args.output / f"{meta['scene_id']}.npz")
    np.savez_compressed(args.output / f"{meta['scene_id']}-memberships.npz",
                        **{key: value.cpu().numpy() for key, value in result.sparse_topk().items()},
                        support=result.support.cpu().numpy())
    if args.mesh_mapping:
        export_scannet200(frozen, args.output / "scannet200", label_ids=taxonomy()["label_ids"],
                          point_indices=np.load(args.mesh_mapping))
    torch.save(dict(queries=runner.perception["queries"].detach().cpu(),
                    class_logits=runner.perception["pred_logits"].detach().cpu()),
               args.output / f"{meta['scene_id']}-queries.pt")
    summary = dict(scene=meta["scene_id"], gaussians=len(state.means),
                   observed_gaussians=result.observed_gaussians, views=len(views),
                   predicted_instances=int(torch.unique(frozen.instance_ids[frozen.instance_ids > 0]).numel()),
                   feedback_rounds=feedback_rounds,
                   geometry_checkpoint=str(geometry_path) if geometry_path else None,
                   prediction_geometry=str(geometry_ply.resolve()),
                   knowledge=None if model.conditioner is None else model.conditioner.knowledge_metadata(),
                   arguments={key: str(value) if isinstance(value, Path) else value
                              for key, value in vars(args).items()})
    (args.output / f"{meta['scene_id']}-run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("scene", "gaussians", "observed_gaussians", "views", "predicted_instances")}))


if __name__ == "__main__":
    main()

