"""python -m category_priors.joint_instance --help"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn joint scene instances, observation roles and class structure")
    parser.add_argument("--threads", type=int, default=4)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="CPU all-contributor scene preparation, without labels")
    prepare.add_argument("--scene-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--views", type=int, default=8)
    prepare.add_argument("--rays-per-view", type=int, default=2048)
    prepare.add_argument("--seed", type=int, default=0)
    prepare.add_argument("--frozen-features", type=Path)
    prepare.add_argument("--dense-features", type=Path)
    prepare.add_argument("--proposal-dir", type=Path)
    prepare.add_argument("--exclude-views", nargs="*", default=[])
    prepare.add_argument("--renderer", choices=("native", "ewa_reference"), default="native")
    prepare.add_argument("--geometry", type=Path)
    labels = sub.add_parser("prepare-targets", help="Separate training/evaluation annotations and mesh correspondence")
    labels.add_argument("--input", type=Path, required=True)
    labels.add_argument("--scans-root", type=Path, required=True)
    labels.add_argument("--mapping-tsv", type=Path, required=True)
    labels.add_argument("--output", type=Path, required=True)
    labels.add_argument("--max-distance", type=float, default=.05)
    learn = sub.add_parser("train")
    learn.add_argument("--manifest", type=Path, required=True)
    learn.add_argument("--output", type=Path, required=True)
    learn.add_argument("--mode", choices=("category", "generic", "none"), default="category")
    learn.add_argument("--epochs", type=int, default=500)
    learn.add_argument("--seed", type=int, default=0)
    learn.add_argument("--device", default="cpu")
    learn.add_argument("--learning-rate", type=float, default=3e-4)
    learn.add_argument("--objects", type=int, default=64)
    learn.add_argument("--regions", type=int, default=4)
    learn.add_argument("--hidden-dim", type=int, default=64)
    learn.add_argument("--iterations", type=int, default=3)
    learn.add_argument("--max-steps", type=int, default=1000)
    learn.add_argument("--calibration-steps", type=int, default=50)
    learn.add_argument("--view-dropout", type=float, default=.2)
    learn.add_argument("--ray-dropout", type=float, default=.1)
    learn.add_argument("--diagnostic-every", type=int, default=100,
                       help="Evaluate unaugmented training scenes every N optimizer steps; 0 disables diagnostics")
    learn.add_argument("--resume", type=Path)
    learn.add_argument("--initialize-from", type=Path, help="Copy shared weights into a fresh paired experiment; never restore optimizer/cursor")
    learn.add_argument("--repair-backbone", action="store_true", help="Opt in to image-quality roles, full-image lifting and spatial feedback")
    learn.add_argument("--full-image-cache", type=Path)
    infer = sub.add_parser("predict", help="Save complete-scene predictions without opening evaluation labels")
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--manifest", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--split", choices=("train", "development", "evaluation"), default="evaluation")
    infer.add_argument("--mode", choices=("category", "generic", "none", "fixed", "shuffled"))
    infer.add_argument("--device", default="cpu")
    infer.add_argument("--seed", type=int, default=0)
    infer.add_argument("--destroy-scale", action="store_true")
    infer.add_argument("--destroy-relations", action="store_true")
    infer.add_argument("--class-threshold", type=float, default=.5,
                       help="Keep low-confidence instances with unknown class; fixed before evaluation")
    evaluate = sub.add_parser("evaluate", help="Matching diagnostics plus official-format exports; not official AP")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--split", choices=("train", "development", "evaluation"), default="evaluation")
    features = sub.add_parser("image-features", help="Frozen DINOv2 patch features for all full images")
    features.add_argument("--images", type=Path, required=True)
    features.add_argument("--encoder", type=Path, required=True, help="Local pretrained Hugging Face DINOv2 directory")
    features.add_argument("--output", type=Path, required=True)
    features.add_argument("--device", default="cpu")
    features.add_argument("--short-side", type=int, default=518)
    proposals = sub.add_parser("proposals", help="Full-image SAM grid, preserving all alternatives in prompt groups")
    proposals.add_argument("--images", type=Path, required=True)
    proposals.add_argument("--checkpoint", type=Path, required=True)
    proposals.add_argument("--output", type=Path, required=True)
    proposals.add_argument("--model-type", choices=("vit_h", "vit_l", "vit_b"), default="vit_h")
    proposals.add_argument("--points-per-side", type=int, default=16)
    proposals.add_argument("--device", default="cpu")
    compare = sub.add_parser("compare", help="Paired frozen scene predictions; all conditions frozen before GT")
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument("--conditions", type=Path, required=True, help="JSON mapping condition names to prediction directories")
    compare.add_argument("--reference", default="baseline")
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--split", choices=("train", "development", "evaluation"), default="evaluation")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    from . import data
    if args.command == "prepare":
        if args.output.exists():
            raise FileExistsError(args.output)
        scene = data.prepare_scene(args.scene_root, args.output, views=args.views,
            rays_per_view=args.rays_per_view, seed=args.seed, frozen_features=args.frozen_features,
            dense_features=args.dense_features, proposal_dir=args.proposal_dir, excluded_views=tuple(args.exclude_views),
            renderer=args.renderer, geometry_path=args.geometry)
        print(json.dumps({"scene": scene.scene_id, "points": len(scene.xyz), "rays": scene.rays.num_rays,
                          "contributors": len(scene.rays.weight), "groups": len(scene.observations),
                          "features": scene.features.shape[1], "metadata": scene.metadata}, indent=2))
    elif args.command == "prepare-targets":
        if args.output.exists():
            raise FileExistsError(args.output)
        print(json.dumps(data.prepare_targets(args.input, args.scans_root, args.mapping_tsv, args.output,
                                             max_distance=args.max_distance), indent=2))
    elif args.command == "image-features":
        from .image_features import extract_features
        extract_features(args.images, args.encoder, args.output, device=args.device, short_side=args.short_side)
    elif args.command == "proposals":
        from .image_features import generate_proposals
        generate_proposals(args.images, args.checkpoint, args.output, model_type=args.model_type,
                           points_per_side=args.points_per_side, device=args.device)
    elif args.command == "compare":
        from .comparison import compare_frozen
        print(json.dumps(compare_frozen(args.manifest, json.loads(args.conditions.read_text()),
            reference=args.reference, output=args.output, split=args.split), indent=2))
    else:
        from . import training
        if args.command == "train":
            if args.initialize_from or args.repair_backbone or args.full_image_cache:
                from .repair_training import train_pair_arm
                if (args.mode, args.objects, args.regions, args.hidden_dim, args.iterations,
                        args.view_dropout, args.ray_dropout, args.diagnostic_every) != ("generic", 32, 4, 32, 2, .2, 0., 50):
                    raise ValueError("Paired repair requires generic K32/R4/D32, two updates, view dropout .2, ray dropout 0 and diagnostics every 50")
                print(train_pair_arm(args.manifest, args.output, initialize_from=args.initialize_from,
                    resume=args.resume, repaired=args.repair_backbone, full_image_cache=args.full_image_cache,
                    device=args.device, max_steps=args.max_steps, learning_rate=args.learning_rate, seed=args.seed))
                return
            print(training.train(args.manifest, args.output, mode=args.mode, epochs=args.epochs, seed=args.seed,
                device=args.device, learning_rate=args.learning_rate, hidden_dim=args.hidden_dim,
                objects=args.objects, regions=args.regions, iterations=args.iterations, resume=args.resume,
                max_steps=args.max_steps, calibration_steps=args.calibration_steps,
                view_dropout=args.view_dropout, ray_dropout=args.ray_dropout,
                diagnostic_every=args.diagnostic_every))
        elif args.command == "predict":
            print(training.predict(args.checkpoint, args.manifest, args.output, split=args.split, device=args.device,
                mode=args.mode, seed=args.seed, destroy_scale=args.destroy_scale, destroy_relations=args.destroy_relations,
                class_threshold=args.class_threshold))
        else:
            print(json.dumps(training.evaluate(args.manifest, args.predictions, split=args.split), indent=2))


if __name__ == "__main__":
    main()
