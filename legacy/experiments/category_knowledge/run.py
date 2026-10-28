"""Run with python -m experiments.category_knowledge STAGE --config FILE.

The CPU pipeline, frozen visual models and PartField can run in separate Python
environments. Their only interchange is explicit JSON/NPZ files.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from category_priors.category_knowledge.io import read_json, write_json, load_bundle, save_bundle, load_knowledge_bank
from category_priors.category_knowledge.types import TargetState, RegionGraph


def prepare(config):
    kind = config["kind"]
    if kind in {"assets", "partfield_checkpoint"}:
        from category_priors.category_knowledge.assets import inspect_assets, download_partfield
        return (inspect_assets if kind == "assets" else download_partfield)(config)
    if kind == "calibration":
        from category_priors.category_knowledge.calibration import prepare_calibration
        manifest = prepare_calibration(config["source_root"], config["output"], **config.get("options", {}))
        return {"manifest": str(manifest)}
    if kind == "historical":
        from category_priors.category_knowledge.historical import prepare_historical, prepare_candidate_inputs
        rows = prepare_historical(config["plan"], config["saved_root"], config["output"])
        if config.get("scene_specs"):
            prepare_candidate_inputs(Path(config["output"]) / "index.json", config["scene_specs"],
                                     k_neighbors=config.get("k_neighbors", 16))
        return {"targets": rows}
    if kind == "historical_candidates":
        from category_priors.category_knowledge.historical import prepare_candidate_inputs
        return {"targets": prepare_candidate_inputs(config["index"], config["scene_specs"],
                                                     k_neighbors=config.get("k_neighbors", 16))}
    if kind == "target":
        # User-defined dynamic concepts use the same interface as diagnostics.
        arrays = _arrays(config["arrays"])
        target = TargetState(**config["target"], initial_g2_ids=arrays["initial_g2_ids"],
                             identity_anchor_ids=arrays.get("identity_anchor_ids", np.empty(0, np.int64)))
        save_bundle(target, config["output"])
        return {"target_uid": target.target_uid, "initial_count": len(target.initial_g2_ids)}
    # Dataset preparation is delegated to the real annotation adapters.
    from category_priors.category_knowledge.data import prepare_dataset
    return prepare_dataset(config)


def _arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name].copy() for name in arrays.files}


def extract(config):
    kind = config["kind"]
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if kind == "candidates":
        from category_priors.category_knowledge.scene import read_scene_xyz, export_candidates
        from category_priors.category_knowledge.historical import load_camera_evidence
        target = load_bundle(config["target"], TargetState)
        source = _arrays(config["source"])["original_ids"] if config.get("source") else ()
        cameras = load_camera_evidence(config["observations"]) if config.get("observations") else ()
        owner = np.asarray(read_json(config["baseline"])["point_labels"]) if config.get("baseline") else None
        xyz = read_scene_xyz(config["scene_xyz"])
        if config.get("expected_scene_xyz_sha256"):
            from category_priors.category_knowledge.reobserve import xyz_digest
            if xyz_digest(xyz) != config["expected_scene_xyz_sha256"]:
                raise ValueError("candidate scene geometry differs from the frozen renderer")
        values = export_candidates(xyz, target, output, source_ids=source,
            camera_evidence=cameras, neighborhood_radius=config.get("neighborhood_radius"),
            k_neighbors=config.get("k_neighbors", 16), current_owner=owner)
        return {"candidate_count": len(values["original_ids"])}
    if kind == "partfield":
        from category_priors.category_knowledge.partfield import extract_file
        return extract_file(config)
    if kind == "regions":
        from category_priors.category_knowledge.regions import build_region_graph
        from category_priors.category_knowledge.historical import load_camera_evidence
        target, data = load_bundle(config["target"], TargetState), _arrays(config["features"])
        cameras = load_camera_evidence(config["observations"]) if config.get("observations") else ()
        graph = build_region_graph(target, data["original_ids"], data["xyz"], data["features"],
            camera_evidence=cameras, current_owner=data.get("current_owner"),
            boundary_labels=data.get("boundary_labels"), n_clusters=config.get("n_clusters", 32),
            random_state=config.get("seed", 0), k_neighbors=config.get("k_neighbors", 8),
            max_connection_distance=config.get("max_connection_distance"))
        save_bundle(graph, output)
        return {"region_count": graph.region_count, "candidate_count": len(graph.original_ids)}
    if kind == "text":
        from category_priors.category_knowledge.observations import AlphaTextEncoder
        encoder = AlphaTextEncoder.from_spec(read_json(config["alpha_spec"]), device=config.get("device", "cuda:0"))
        def record_text_source(graph):
            graph.metadata["missing_fields"] = [field for field in graph.metadata.get("missing_fields", [])
                                                if field != "text_features"]
            graph.metadata["text_encoder"] = {**getattr(encoder, "metadata", {}),
                                              "spec_path": str(Path(config["alpha_spec"]).resolve())}
        if config.get("bank"):
            from category_priors.category_knowledge.types import KnowledgeGraph
            bank = Path(config["bank"])
            source_index = read_json(bank / "index.json")
            rows = []
            for index, row in enumerate(source_index["graphs"]):
                graph = load_bundle(bank / row["path"], KnowledgeGraph)
                graph.text_features = encoder.encode(graph.part_names)
                record_text_source(graph)
                save_bundle(graph, output / row["path"])
                rows.append(dict(row))
                if (index + 1) % 100 == 0:
                    print(f"Encoded text for {index + 1}/{len(source_index['graphs'])} objects", flush=True)
            write_json(output / "index.json", {**source_index, "graphs": rows})
            return {"encoded_graphs": len(rows), "text_dim": 768}
        graph = load_bundle(config["regions"], RegionGraph)
        graph.text_features = encoder.encode(graph.region_names)
        graph.text_features[np.asarray([name.strip().casefold() == "unknown" for name in graph.region_names])] = 0
        graph.metadata["text_reencoding_required_region_ids"] = []
        record_text_source(graph)
        save_bundle(graph, output)
        return {"encoded_regions": graph.region_count, "text_dim": 768}
    if kind in {"qwen_knowledge", "qwen_observation"}:
        from category_priors.category_knowledge.observations import (
            QwenKnowledgeAdapter, apply_knowledge_proposal, apply_observation_interpretation,
        )
        adapter = QwenKnowledgeAdapter.from_local(**config.get("model", {}))
        try:
            if kind == "qwen_knowledge":
                result = adapter.propose_knowledge(config["concept"], read_json(config["sources"])["sources"])
                graph = apply_knowledge_proposal(result, uid=config.get("knowledge_uid"))
                destination = Path(config.get("knowledge_output", output.parent / (output.stem + "-knowledge")))
                rows = []
                if graph is not None:
                    save_bundle(graph, destination / "hypothesis")
                    rows.append({"uid": graph.uid, "path": "hypothesis"})
                write_json(destination / "index.json", {"graphs": rows, "training_allowed": False})
                result["knowledge_bank"] = str(destination)
                result["training_allowed"] = False
            else:
                target, regions = load_bundle(config["target"], TargetState), load_bundle(config["regions"], RegionGraph)
                result = adapter.interpret_observation(config["images"], target, regions)
                target, regions = apply_observation_interpretation(target, regions, result)
                destination = Path(config.get("interpretation_output", output.parent / (output.stem + "-interpreted")))
                save_bundle(target, destination / "target")
                save_bundle(regions, destination / "regions")
                result["interpreted_target"] = str(destination / "target")
                result["interpreted_regions"] = str(destination / "regions")
            write_json(output, result)
            return {"output": str(output)}
        finally:
            adapter.close()
    if kind == "sam":
        from category_priors.category_knowledge.observations import sam_candidates
        from experiments.category_relations.models import Sam3Adapter
        adapter = Sam3Adapter(**config.get("model", {}))
        try:
            proposals = sam_candidates(config["image"], config["phrases"], adapter=adapter,
                                       refinement=config.get("refinement"))
            output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output / "masks.npz", **{f"mask_{i}": p.mask for i, p in enumerate(proposals)})
            write_json(output / "proposals.json", {"camera_uid": config["camera_uid"],
                "proposals": [{"key": f"mask_{i}", "phrase": p.phrase, "score": p.score,
                               "source": p.source, "metadata": p.metadata} for i, p in enumerate(proposals)]})
            return {"proposal_count": len(proposals)}
        finally:
            adapter.close()
    if kind == "project":
        from PIL import Image
        from category_priors.category_knowledge.scene import FrozenSceneObserver
        from category_priors.category_knowledge.reobserve import xyz_digest
        observer = FrozenSceneObserver(config["scene_spec"], config["scene_assets"])
        target = load_bundle(config["target"], TargetState)
        if target.scene_id != observer.assets.scene_id:
            raise ValueError("projection must use the target's original frozen scene")
        if config["camera_uid"] in target.excluded_camera_ids:
            raise ValueError("heldout camera cannot be used for reobservation")
        values = observer.project(config["camera_uid"], target.initial_g2_ids)
        output.mkdir(parents=True, exist_ok=True)
        Image.fromarray(values["rgb"]).save(output / "rgb.png")
        np.savez_compressed(output / "camera.npz", camera_uid=np.asarray(config["camera_uid"]),
            **{key: values[key] for key in ("original_ids", "maximum", "opacity")})
        write_json(output / "projection.json", {"camera_uid": config["camera_uid"],
            "scene_id": target.scene_id, "scene_xyz_sha256": xyz_digest(observer.assets.xyz_scene),
            "frozen_asset_identity": observer.assets.identity_sha256})
        return {"camera_uid": config["camera_uid"], "image": str(output / "rgb.png")}
    if kind == "measure":
        from category_priors.category_knowledge.scene import FrozenSceneObserver
        observer = FrozenSceneObserver(config["scene_spec"], config["scene_assets"])
        def masks(rows):
            return [_arrays(row["path"])[row["key"]] for row in rows]
        row = observer.measure(config["camera_uid"], masks(config["target_masks"]), masks(config.get("external_masks", [])))
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "camera.npz", **{k: v for k, v in row.items() if isinstance(v, np.ndarray)})
        write_json(output / "observations.json", {"observations": [{k: v for k, v in row.items() if not isinstance(v, np.ndarray)} | {"arrays": "camera.npz"}]})
        return {"camera_uid": row["camera_uid"]}
    raise ValueError(f"unsupported extraction kind: {kind}")


def train(config):
    if config.get("streaming", False):
        from experiments.category_knowledge.train_streaming import run_training
        return run_training(config)
    from category_priors.category_knowledge.samples import make_training_samples, load_calibration_samples
    from category_priors.category_knowledge.model import CategoryKnowledgeModel
    from category_priors.category_knowledge.training import TrainingConfig, fit_model, save_checkpoint
    import torch
    bank = load_knowledge_bank(config["bank"])
    train_graphs = [g for g in bank if g.metadata.get("split") == "train"]
    val_graphs = [g for g in bank if g.metadata.get("split") in {"val", "validation"}]
    if not train_graphs or not val_graphs:
        raise ValueError("real object-disjoint training and validation annotations are required")
    if not config.get("adapter_stress_only", False):
        concepts = {g.concept.casefold() for g in train_graphs}
        if not {"chair", "table"} <= concepts or any(g.provenance.get("dataset") not in {"PartNet", "StructureNet"} for g in train_graphs + val_graphs):
            raise ValueError("main training requires PartNet Chair/Table annotations; Tiny is adapter_stress_only")
        if any(g.metadata.get("training_role") != "main_structure_supervision" for g in train_graphs + val_graphs):
            raise ValueError("main structural training requires annotated part instances/hierarchy; semantic_adapter_only is insufficient")
    training_config = TrainingConfig(**config.get("training", {}))
    torch.manual_seed(training_config.seed)
    feature_index = Path(config["feature_index"]).resolve()
    features = {uid: str((feature_index.parent / path).resolve()) if isinstance(path, str) else path
                for uid, path in read_json(feature_index)["features"].items()}
    samples = make_training_samples(train_graphs, train_graphs, features, seed=training_config.seed,
                                    augmentations=config.get("augmentations", 4))
    validation = make_training_samples(val_graphs, train_graphs, features, seed=training_config.seed + 10000,
                                       augmentations=config.get("validation_augmentations", 2))
    if config.get("calibration"):
        samples.extend(load_calibration_samples(config["calibration"], train_graphs[0]))
    text_dimensions = {g.text_features.shape[1] for g in bank if g.text_features.shape[1]}
    if len(text_dimensions) > 1:
        raise ValueError("all dynamic texts must use one frozen encoder")
    model = CategoryKnowledgeModel(text_dim=next(iter(text_dimensions), config.get("text_dim", 768))).to(config.get("device", "cpu"))
    result = fit_model(model, samples, validation, training_config)
    save_checkpoint(model, config["output"], result=result, metadata={
        "bank": config["bank"], "feature_index": config["feature_index"],
        "adapter_stress_only": config.get("adapter_stress_only", False), "frozen_backbones": True})
    return {"checkpoint": config["output"], "training": result}


def infer(config):
    from category_priors.category_knowledge.pipeline import run_comparison, infer_object, export_scene_comparison
    if config.get("kind") == "scene":
        targets = [load_bundle(path, TargetState) for path in config["targets"]]
        decisions = {mode: [load_bundle(path) for path in paths] for mode, paths in config["decisions"].items()}
        result = export_scene_comparison(read_json(config["baseline"]), targets, decisions,
                                        config["output"], scene_id=config["scene_id"])
        return {mode: row["summary"] for mode, row in result.items()}
    from category_priors.category_knowledge.training import load_checkpoint
    target = load_bundle(config["target"], TargetState)
    regions = load_bundle(config["regions"], RegionGraph)
    bank = load_knowledge_bank(config["bank"]) if config.get("bank") else []
    model, metadata = load_checkpoint(config["checkpoint"], device=config.get("device", "cpu"))
    dimensions = {graph.text_features.shape[1] for graph in [regions, *bank] if graph.text_features.shape[1]}
    if dimensions - {model.text_dim}:
        raise ValueError(f"query/bank text dimensions {sorted(dimensions)} differ from checkpoint text_dim={model.text_dim}")
    kwargs = {key: config[key] for key in ("top_k", "time_limit", "pose_hypotheses", "excluded_object_ids", "change_weight") if key in config}
    results = run_comparison(target, regions, bank, model, config["output"],
                             modes=config.get("modes", ["generic", "node", "structure"]), **kwargs)
    if config.get("reobserve"):
        from category_priors.category_knowledge.observations import choose_reobservation
        from category_priors.category_knowledge.reobserve import execute_reobservation, precomputed_reobservation
        update = config["reobserve"]
        selector = results.get("structure") or infer_object(target, regions, bank, model, mode="structure", **kwargs)
        request = choose_reobservation(target, regions, selector["match"], update["cameras"])
        destination = Path(config["output"]) / "reobserved"
        write_json(destination / "request.json", request)
        if request is None:
            write_json(destination / "job.json", {"status": "no_eligible_camera", "observation_added": False})
        else:
            # Release the small learned model's CUDA allocation before launching
            # separate frozen backbones. All paired follow-up modes use CPU here.
            model.to("cpu")
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            replay = (update.get("kind") == "precomputed_replay" or "regions_by_camera" in update
                      or isinstance(update.get("regions"), (str, Path)))
            callback = precomputed_reobservation if replay else execute_reobservation
            new_regions = callback(request, target, regions, update, destination / "acquisition")
            if new_regions is not None:
                if new_regions.text_features.shape[1] not in {0, model.text_dim}:
                    raise ValueError("reobserved query text dimension differs from the frozen checkpoint")
                run_comparison(target, new_regions, bank, model, destination, modes=list(results), **kwargs)
                comparison = read_json(destination / "comparison.json")
                comparison.update(setting="precomputed_replay" if replay else "reobserved",
                    new_camera_uid=request["camera_uid"], acquisition_selector="structure",
                    acquisition_shared_across_modes=True, fixed_comparison=str(Path(config["output"]).resolve()))
                write_json(destination / "comparison.json", comparison)
            write_json(destination / "job.json", read_json(destination / "acquisition/job.json"))
    write_json(Path(config["output"]) / "model.json", metadata)
    return {mode: {"status": row["match"].status, "members": len(row["members"])} for mode, row in results.items()}


def _scene_payload(path):
    value = read_json(path)
    return value.get("payload", value)


def _pixel_view_reports(config, target, mode):
    from category_priors.category_knowledge.evaluation import pixel_metrics
    reports = []
    cameras = set()
    for view in config.get("pixel_views", ()):
        camera = view["camera_uid"]
        if camera in cameras:
            raise ValueError("one pixel evaluation record per physical camera is required")
        cameras.add(camera)
        role = view.get("role", "heldout")
        if role not in {"heldout", "construction_diagnostic"}:
            raise ValueError("pixel view role must be heldout or construction_diagnostic")
        if (camera in target.excluded_camera_ids) != (role == "heldout"):
            raise ValueError("pixel evaluation role disagrees with the target's frozen heldout cameras")
        def read_camera(path):
            value = _arrays(path)
            if "camera_uid" not in value or value["camera_uid"].shape != () or str(value["camera_uid"].item()) != camera:
                raise ValueError("prediction and truth NPZ must explicitly declare the same camera_uid")
            return value
        truth = read_camera(view["truth"])
        prediction_paths = view["predictions"]
        if "g2" not in prediction_paths or mode not in prediction_paths:
            raise ValueError("pixel comparison needs both frozen g2 and requested mode projections")
        before = read_camera(prediction_paths["g2"])
        after = read_camera(prediction_paths[mode])
        mask_key, truth_key, known_key = view.get("prediction_key", "mask"), view.get("truth_key", "mask"), view.get("known_key", "known")
        old = pixel_metrics(before[mask_key], truth[truth_key], truth[known_key])
        new = pixel_metrics(after[mask_key], truth[truth_key], truth[known_key])
        reports.append({"camera_uid": camera, "role": role, "before": old, "after": new,
                        "delta_iou": new["iou"] - old["iou"] if old["iou"] is not None and new["iou"] is not None else None})
    return reports


def evaluate(config):
    from category_priors.category_knowledge.evaluation import evaluate_membership, evaluate_paired_scene_instances
    from category_priors.category_knowledge.report import write_object_report
    root = Path(config["comparison"])
    if config.get("kind") == "scene":
        truth = _arrays(config["truth"])
        initial = _scene_payload(config.get("initial", root / "g2-scene.json"))
        modes = config.get("modes") or [path.name.removesuffix("-scene.json")
            for path in sorted(root.glob("*-scene.json")) if path.name != "g2-scene.json"]
        if not modes:
            raise ValueError("scene evaluation requires at least one frozen scene comparison")
        kwargs = {key: truth[key] for key in ("known", "point_indices") if key in truth}
        if "instance_classes" in truth:
            kwargs["truth_instance_classes"] = truth["instance_classes"]
        result = {mode: evaluate_paired_scene_instances(initial, _scene_payload(root / f"{mode}-scene.json"),
            truth["instance_ids"], scene_id=config["scene_id"],
            physical_scene_id=config.get("physical_scene_id", config["scene_id"]),
            class_name_to_id=config.get("class_name_to_id"), iou_threshold=config.get("iou_threshold", .5), **kwargs)
            for mode in modes}
        write_json(root / "scene-evaluation.json", result)
        return result
    target, graph = load_bundle(root / "target", TargetState), load_bundle(root / "regions", RegionGraph)
    truth = _arrays(config["truth"]) if config.get("truth") else None
    scene_metrics = read_json(config["scene_evaluation"]) if config.get("scene_evaluation") else {}
    result = {}
    for mode in read_json(root / "comparison.json")["modes"]:
        dest = root / mode
        match, decision = load_bundle(dest / "match"), load_bundle(dest / "decision")
        members = _arrays(dest / "members.npz")["original_ids"]
        metrics = evaluate_membership(target.initial_g2_ids, members, truth["truth_target_ids"], truth["known_ids"], decision) if truth else None
        pixels = _pixel_view_reports(config, target, mode)
        views = config.get("views", [])
        report = write_object_report(dest, target, graph, match, decision,
            metrics={"object": {"membership_3d": metrics, "pixel_views": pixels} if pixels else metrics,
                     "scene": scene_metrics.get(mode)}, views=views)
        result[mode] = {"object": metrics, "pixel_views": pixels, "scene": scene_metrics.get(mode), "report": str(report)}
    write_json(root / "evaluation.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "extract", "train", "infer", "evaluate"))
    parser.add_argument("--config", required=True, help="JSON configuration; paths are explicit")
    args = parser.parse_args(argv)
    result = globals()[args.stage](read_json(args.config))
    from category_priors.category_knowledge.io import json_value
    import json
    print(json.dumps(json_value(result), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
