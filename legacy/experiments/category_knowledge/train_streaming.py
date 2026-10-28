"""CPU-only full-bank training with bounded loading and epoch-boundary resume."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="resume the last completed epoch")
    parser.add_argument("--validate-only", action="store_true", help="inspect complete indexes and one sample per split")
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    run_training(cfg, config_path=config_path, resume=args.resume, validate_only=args.validate_only)
    return 0


def run_training(cfg, *, config_path=None, resume=False, validate_only=False):
    config_path = Path(config_path).resolve() if config_path is not None else Path.cwd() / "config.json"
    resume = bool(resume or cfg.get("resume", False))
    threads = int(cfg.get("cpu_threads", 4))
    if threads < 1:
        raise ValueError("cpu_threads must be positive")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    import torch
    from category_priors.category_knowledge.io import write_json
    from category_priors.category_knowledge.model import CategoryKnowledgeModel
    from category_priors.category_knowledge.samples import AugmentationConfig
    from category_priors.category_knowledge.streaming import (
        CalibrationSampleSource, CombinedSampleSource, IndexedKnowledgeStore, ObjectSampleSource,
    )
    from category_priors.category_knowledge.training import TrainingConfig, fit_model_streaming, save_checkpoint
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)

    def path(value):
        value = Path(value)
        return value if value.is_absolute() else config_path.parent / value

    output = path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    training = TrainingConfig(**cfg.get("training", {}))
    augmentation = AugmentationConfig(**cfg.get("augmentation", {}))
    store = IndexedKnowledgeStore(path(cfg["bank"]), path(cfg["feature_index"]),
                                  expected_objects=cfg.get("expected_objects"), concepts=cfg.get("concepts"),
                                  required_text_dim=cfg.get("required_text_dim"), **cfg.get("cache", {}))
    train = ObjectSampleSource(store, "train", augmentations=cfg.get("train_augmentations", 4),
                               seed=training.seed, config=augmentation)
    validation = ObjectSampleSource(store, "validation", augmentations=cfg.get("validation_augmentations", 1),
                                    seed=training.seed, config=augmentation)
    fingerprint_parts = [store.fingerprint]
    if cfg.get("calibration_manifest"):
        reference, _ = store.get(train.reference_uids[0])
        calibration = CalibrationSampleSource(path(cfg["calibration_manifest"]), reference,
                                               max_rows=cfg.get("calibration_max_rows", 2048), seed=training.seed)
        fingerprint_parts.append(calibration.fingerprint)
        train = CombinedSampleSource(train, calibration)
    # A resumed run may extend its epoch/patience budget without changing data,
    # model, sampling, losses or optimizer settings.
    identity_config = json.loads(json.dumps(cfg))
    identity_config.pop("resume", None)
    for key in ("max_epochs", "patience"):
        identity_config.get("training", {}).pop(key, None)
    configuration_hash = sha256(json.dumps(identity_config, sort_keys=True).encode()).hexdigest()
    data_hash = sha256("|".join(fingerprint_parts).encode()).hexdigest()
    from category_priors import category_knowledge
    source_root = Path(category_knowledge.__file__).parent
    code = sha256()
    for filename in ("model.py", "training.py", "samples.py", "streaming.py", "geometry.py", "hierarchy.py", "pooling.py", "types.py"):
        code.update((source_root / filename).read_bytes())
    code_hash = code.hexdigest()
    split_counts = {split: {"graphs": sum(row.split == split for row in store.records.values()),
                            "physical_objects": len(store.physical_by_split[split])}
                    for split in ("train", "validation")}
    summary = {"config": cfg, "config_sha256": configuration_hash, "data_fingerprint": data_hash, "implementation_sha256": code_hash,
               "splits": split_counts, "training_physical_objects_including_calibration": len(train.object_uids),
               "train_samples_per_epoch": sum(train.sample_count(uid) for uid in train.object_uids),
               "validation_samples_per_epoch": sum(validation.sample_count(uid) for uid in validation.object_uids),
               "validation_source": "all declared official CAD validation objects; fixed augmentations",
               "reference_selection": "train only; same-object exact / uniform cross-object semantic alternation",
               "device": "cpu", "cpu_threads": threads, "resume_granularity": "completed_epoch"}
    if validate_only:
        for source in (train, validation):
            sample = next(iter(source.iter_object_samples(source.object_uids[0], 0)))
            summary.setdefault("sample_checks", []).append({"physical_object_uid": sample.physical_object_uid,
                    "regions": sample.regions.region_count, "reference_parts": len(sample.reference.part_names),
                    "reference_mode": sample.metadata.get("reference_mode"), "text_dim": sample.regions.text_features.shape[1]})
        write_json(output / "input_validation.json", {**summary, "cache": store.stats()})
        print(json.dumps({"phase": "input_validation_complete", **summary["splits"], "cache": store.stats()}), flush=True)
        return summary
    checkpoint = output / "last.pt"
    if checkpoint.exists() and not resume:
        raise ValueError("output contains last.pt; use --resume or choose a new output directory")
    state = None
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state.get("config_sha256") != configuration_hash or state.get("data_fingerprint") != data_hash
                or state.get("implementation_sha256") != code_hash):
            raise ValueError("resume config or input fingerprints changed")
    write_json(output / "run.json", summary)
    torch.manual_seed(training.seed)
    model = CategoryKnowledgeModel(text_dim=cfg.get("text_dim", 768)).cpu()
    started = time.time()

    def progress(value):
        value = {**value, "updated_at_unix": time.time(), "cache": store.stats()}
        write_json(output / "progress.json", value)
        print(json.dumps(value, sort_keys=True), flush=True)

    def save_epoch(value):
        value = {**value, "config_sha256": configuration_hash, "data_fingerprint": data_hash, "implementation_sha256": code_hash}
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save(value, temporary)
        temporary.replace(checkpoint)
        # Publish the best model after each completed full-validation epoch.
        current = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        model.load_state_dict(value["best_state_dict"])
        from category_priors.category_knowledge.training import TrainingResult
        result = TrainingResult(value["history"], value["best_epoch"], value["best_validation_loss"],
                                value["train_object_uids"], value["validation_object_uids"], asdict(training), value["input_summary"])
        save_checkpoint(model, output / "model.pt", result=result,
                        metadata={"data_fingerprint": data_hash, "validation_source": summary["validation_source"]})
        model.load_state_dict(current)
        write_json(output / "history.json", value["history"])
        progress({"phase": "epoch_complete", **value["history"][-1], "best_epoch": value["best_epoch"],
                  "best_validation_loss": value["best_validation_loss"], "stale_epochs": value["stale_epochs"]})

    progress({"phase": "starting", "resumed_from_epoch": state["completed_epoch"] if state else 0,
              "train_objects": len(train.object_uids), "validation_objects": len(validation.object_uids)})
    result = fit_model_streaming(model, train, validation, training, resume_state=state,
                                 checkpoint_callback=save_epoch, progress_callback=progress,
                                 progress_every=cfg.get("progress_every", 100))
    save_checkpoint(model, output / "model.pt", result=result,
                    metadata={"data_fingerprint": data_hash, "validation_source": summary["validation_source"]})
    write_json(output / "training_result.json", asdict(result))
    progress({"phase": "complete", "best_epoch": result.best_epoch, "best_validation_loss": result.best_validation_loss,
              "epochs": len(result.history), "elapsed_seconds": time.time() - started})
    return {"output": str(output), "best_epoch": result.best_epoch,
            "best_validation_loss": result.best_validation_loss, "epochs": len(result.history)}


if __name__ == "__main__":
    sys.exit(main())
