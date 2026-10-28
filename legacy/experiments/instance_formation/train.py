"""Train shared queries/priors with actual PanSt3R and optional native 3DGS."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from category_priors.instance_formation.data import ScanNetViews, taxonomy, physical_id
from category_priors.instance_formation.model import InstanceFormationModel
from category_priors.instance_formation.panst3r_adapter import load_panst3r_checkpoint, SharedQueryPanSt3R
from category_priors.instance_formation.training import FormationTrainer


def validate_scene_lists(training, development, *, require_gaussians=False):
    """Validate the complete supplied splits before loading the large backbone."""
    def inspect(paths):
        records = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
        identities = [row["scene_id"] for row in records]
        if not records or len(set(identities)) != len(identities):
            raise ValueError("Scene lists must be nonempty and contain no duplicate scans")
        if any(not row.get("frames") for row in records):
            raise ValueError("Every training/development scan must contain prepared views")
        return records, {row.get("physical_scene_id") or physical_id(row["scene_id"]) for row in records}

    records, train_ids = inspect(training)
    if require_gaussians:
        missing = [row["scene_id"] for row in records
                   if not row.get("gaussian_ply") or not Path(row["gaussian_ply"]).is_file()]
        if missing:
            raise FileNotFoundError(f"Gaussian supervision requires every training PLY; missing {len(missing)}: {missing[:8]}")
    if development is not None:
        _, development_ids = inspect(development)
        if train_ids & development_ids:
            raise ValueError(f"Training/development physical scenes overlap: {sorted(train_ids & development_ids)}")


def ending_epoch(start, total, requested=None):
    end = total if requested is None else requested
    if not 0 <= start <= end <= total:
        raise ValueError("Require resume epoch <= --end-epoch <= configured total epochs")
    return end


def add_generation_arguments(parser):
    parser.add_argument("--genia-checkpoints", type=Path)
    parser.add_argument("--genia-config", type=Path, help="Optional GenIAFitConfig overrides")
    parser.add_argument("--feedback-rounds", type=int, default=3)
    parser.add_argument("--feedback-size", type=int, default=64)
    parser.add_argument("--feedback-perturbation", type=float, default=.2)


def configure_generation(model, args):
    if not args.genia_checkpoints:
        return None
    from category_priors.instance_formation.genia_adapter import GenIABackend, GenIAFitConfig
    settings = json.loads(args.genia_config.read_text()) if args.genia_config else {}
    settings.update(source_root=str(args.upstreams / "GenIA"),
                    sam3d_source=str(args.upstreams / "sam-3d-objects"),
                    checkpoint_dir=str(args.genia_checkpoints),
                    output_dir=str(args.output / "shape_fits"), device=args.device,
                    num_candidates=args.candidates)
    backend = GenIABackend(GenIAFitConfig(**settings))
    model.configure_feedback(backend, rounds=args.feedback_rounds, size=args.feedback_size,
                             perturbation_std=args.feedback_perturbation)
    return backend


def apply_knowledge_intervention(model, args):
    """CLI intervention is applied after loading the same learned weights."""
    if model.conditioner is None:
        return
    prior = model.conditioner
    prior.knowledge_mode = args.knowledge_mode
    prior.knowledge_seed = args.knowledge_seed
    generator = torch.Generator().manual_seed(args.knowledge_seed)
    prior.knowledge_permutation.copy_(torch.randperm(len(prior.class_names), generator=generator).to(
        prior.knowledge_permutation.device))


def build_model(args, classes, *, for_training=False):
    if for_training and args.shape_bank:
        manifest = json.loads((args.shape_bank / "index.json").read_text())
        if any(not row.get("training_eligible", True) for row in manifest["metadata"]):
            raise ValueError("Runtime-only CAD probes cannot be used as a formal training shape bank")
    backbone = load_panst3r_checkpoint(
        args.pretrained, panst3r_root=args.upstreams / "panst3r", must3r_root=args.upstreams / "must3r", device=args.device)
    for name, parameter in backbone.named_parameters():
        parameter.requires_grad_(name.startswith("panoptic_decoder."))
    backbone.must3r_encoder_requires_grad = False
    backbone.must3r_decoder_requires_grad = False
    unfrozen = getattr(args, "unfreeze_geometry_layers", 0)
    if unfrozen:
        blocks = backbone.must3r_decoder.blocks_dec
        if not 0 < unfrozen <= len(blocks):
            raise ValueError("unfreeze_geometry_layers exceeds the actual MUSt3R decoder depth")
        for block in blocks[-unfrozen:]:
            block.requires_grad_(True)
        backbone.must3r_decoder_requires_grad = True
    backbone.set_vocab(classes, device=args.device)
    perception = SharedQueryPanSt3R(backbone)
    conditioner = None
    mask_dim = backbone.panoptic_decoder.mask_transformer.mask_embed.layers[-1].out_features
    if args.shape_bank or getattr(args, "category_only", False) or getattr(args, "metric_priors", None):
        from category_priors.instance_formation.shape_bank import ShapeBank
        from category_priors.instance_formation.shape_priors import ShapePriorConditioner
        bank = ShapeBank.load(args.shape_bank) if args.shape_bank else None
        if bank is not None and tuple(bank.class_names) != tuple(classes):
            raise ValueError("Shape bank must use the ordered ScanNet200 vocabulary")
        conditioner = ShapePriorConditioner(bank, class_names=classes, query_dim=perception.query_dim,
                                           mask_feature_dim=mask_dim,
                                           class_metric_statistics=getattr(args, "metric_priors", None),
                                           knowledge_mode=getattr(args, "knowledge_mode", "correct"),
                                           knowledge_seed=getattr(args, "knowledge_seed", 20261026),
                                           num_candidates=args.candidates)
    return InstanceFormationModel(perception, mask_dim=mask_dim, conditioner=conditioner).to(args.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstreams", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True, help="Prepared training scene manifest list")
    parser.add_argument("--development-scenes", type=Path, help="Complete held-out development scene manifest list")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--shape-bank", type=Path)
    parser.add_argument("--category-only", action="store_true")
    parser.add_argument("--metric-priors", type=Path)
    parser.add_argument("--knowledge-mode", choices=("correct", "agnostic", "shuffled"), default="correct")
    parser.add_argument("--knowledge-seed", type=int, default=20261026)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--end-epoch", type=int, help="Exclusive stopping epoch; does not change the total learning-rate schedule")
    parser.add_argument("--supervision", choices=("auto", "perception", "gaussian"), default="auto",
                        help="perception ignores all PLYs; gaussian requires every training PLY; auto preserves legacy behavior")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--geometry-training", action="store_true")
    parser.add_argument("--unfreeze-geometry-layers", type=int)
    add_generation_arguments(parser)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.unfreeze_geometry_layers = (config.get("unfreeze_geometry_layers", 0)
                                    if args.unfreeze_geometry_layers is None else args.unfreeze_geometry_layers)
    config["unfreeze_geometry_layers"] = args.unfreeze_geometry_layers
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.geometry_training:
        config["geometry_training"] = True
    config["supervision"] = args.supervision
    config["feedback_enabled"] = bool(args.genia_checkpoints)
    if args.supervision == "perception" and (config.get("geometry_training", False) or args.genia_checkpoints):
        parser.error("--supervision perception excludes --geometry-training and --genia-checkpoints")
    manifests = json.loads(args.scenes.read_text(encoding="utf-8"))
    development_manifests = (json.loads(args.development_scenes.read_text(encoding="utf-8"))
                             if args.development_scenes else None)
    validate_scene_lists(manifests, development_manifests,
                         require_gaussians=args.supervision == "gaussian" or config.get("geometry_training", False))
    torch.manual_seed(config["seed"])
    classes = taxonomy()["class_names"]
    model = build_model(args, classes, for_training=True)
    configure_generation(model, args)
    trainer = FormationTrainer(model, classes, config, device=args.device)
    dataset = ScanNetViews(manifests, views_per_sample=config["views_per_sample"],
                           long_side=config["long_side"], seed=config["seed"])
    development = (ScanNetViews(development_manifests, views_per_sample=config["views_per_sample"],
                               long_side=config["long_side"], seed=config["seed"])
                   if development_manifests is not None else None)
    start = trainer.resume(args.resume) if args.resume else 0
    end = ending_epoch(start, config["epochs"], args.end_epoch)
    apply_knowledge_intervention(model, args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(
        dict(config=config, arguments={key: str(value) if isinstance(value, Path) else value
                                      for key, value in vars(args).items()},
             class_names=classes,
             knowledge=None if model.conditioner is None else model.conditioner.knowledge_metadata()),
        indent=2), encoding="utf-8")
    for epoch in range(start, end):
        values = trainer.train_epoch(dataset, epoch, output_dir=args.output, save_checkpoint=False)
        with (args.output / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(epoch=epoch, scenes=values)) + "\n")
        if development is not None:
            validation = trainer.validate_perception(development)
            score = validation["physical_scene_mean"]
            improved = trainer.best_validation is None or score < trainer.best_validation
            with (args.output / "validation.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(epoch=epoch, **validation)) + "\n")
            if improved:
                trainer.best_validation, trainer.best_validation_epoch = score, epoch
                trainer.save(args.output / "best.pt", epoch)
            print(dict(epoch=epoch, validation_metric=validation["metric"], validation=score,
                       best_validation=trainer.best_validation, best_epoch=trainer.best_validation_epoch), flush=True)
        trainer.save(args.output / "latest.pt", epoch)


if __name__ == "__main__":
    main()
