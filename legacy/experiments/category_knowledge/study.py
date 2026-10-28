"""CPU preparation and reporting for frozen real-scene comparisons."""
import argparse
from category_priors.category_knowledge.io import read_json
from category_priors.category_knowledge.scene_study import prepare_scene, preview_scene, run_scene, evaluate_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare-scene", "preview-scene", "run-scene", "evaluate-scene",
                                          "prepare-historical", "run-historical", "evaluate-historical"))
    parser.add_argument("--config")
    parser.add_argument("--root")
    parser.add_argument("--bank")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output")
    parser.add_argument("--comparison")
    parser.add_argument("--feature-index")
    args = parser.parse_args()
    config = read_json(args.config) if args.config else {}
    config.update({key: getattr(args, key) for key in ("root", "bank", "checkpoint", "output", "comparison", "feature_index") if getattr(args, key)})
    if args.stage.endswith("historical"):
        from category_priors.category_knowledge.historical_study import prepare_historical_study, run_historical_study, evaluate_historical_study
        if "root" not in config:
            parser.error("historical stages require root")
        required = {"prepare-historical": ("plan", "output"), "run-historical": ("bank", "checkpoint", "output"), "evaluate-historical": ()}
        for key in required[args.stage]:
            if key not in config:
                parser.error(f"{args.stage} requires {key}")
        function = {"prepare-historical": prepare_historical_study, "run-historical": run_historical_study,
                    "evaluate-historical": evaluate_historical_study}[args.stage]
        result = function(config)
        print({"stage": args.stage, "objects": result.get("objects", result.get("targets")),
               "baseline_only": result.get("baseline_only")})
    elif args.stage == "prepare-scene":
        if not args.config:
            parser.error("prepare-scene requires --config")
        result = prepare_scene(config)
        print({"scene_id": result["scene_id"], "targets": result["targets"]})
    elif args.stage == "preview-scene":
        if not args.root:
            parser.error("preview-scene requires --root")
        print(preview_scene(args.root))
    elif args.stage == "run-scene":
        for key in ("root", "bank", "checkpoint", "output"):
            if key not in config:
                parser.error(f"run-scene requires {key} in --config or --{key}")
        result = run_scene(config)
        print({"scene_id": result["scene_id"], "objects": result["objects"], "scene_summaries": result["scene_summaries"]})
    else:
        if "root" not in config:
            parser.error("evaluate-scene requires --root or root in --config")
        result = evaluate_scene(config)
        print({"scene_id": result["scene_id"], "baseline_only": result["baseline_only"], "objects": result["objects"]})


if __name__ == "__main__":
    main()
