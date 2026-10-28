"""Train all scene memberships; freeze predictions before opening annotations."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .data import load_scene, load_targets, read_manifest, taxonomy
from .evaluation import (FrozenPredictions, evaluate_predictions, export_scannet200,
                         load_frozen_predictions, save_frozen_predictions, freeze_predictions)
from .losses import JointInstanceCriterion, LossConfig
from .model import JointInstanceConfig, JointInstanceModel
from .observations import ObservationRoleModel, infer_training_role_labels
from .types import RayBundle, SceneInput
from .augmentation import augment_evidence


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _training_statistics(rows: list[dict], num_classes: int) -> tuple[torch.Tensor, int]:
    counts = torch.zeros(num_classes)
    largest = 0
    for row in rows:
        targets = load_targets(row["target"])
        classes = targets.instance_classes
        counts += torch.bincount(classes[classes >= 0], minlength=num_classes)
        largest = max(largest, len(classes))
    if counts.sum() == 0:
        raise ValueError("No known training classes")
    return counts, largest


def train(manifest_path: str | Path, output_dir: str | Path, *, mode: str = "category",
          epochs: int = 500, seed: int = 0, device: str = "cpu", learning_rate: float = 3e-4,
          hidden_dim: int = 64, objects: int = 64, regions: int = 4, iterations: int = 3,
          resume: str | Path | None = None, max_steps: int | None = 1000,
          calibration_steps: int = 50, loss_config: LossConfig | None = None,
          view_dropout: float = .2, ray_dropout: float = .1,
          diagnostic_every: int = 100) -> Path:
    """Independent full-training comparisons use the same seed/data/step budget.

    Fixed and shuffled binding are interventions, not alternative baseline training.
    Resume restores optimizer, loop cursor and random state as well as the model.
    """
    if mode not in ("none", "generic", "category"):
        raise ValueError("Train none/generic/category; fixed/shuffled are checkpoint interventions")
    if epochs < 1 or (max_steps is not None and max_steps < 1) or diagnostic_every < 0:
        raise ValueError("Epochs/maximum steps must be positive and diagnostic interval nonnegative")
    manifest = read_manifest(manifest_path)
    rows = manifest.get("train", [])
    if not rows:
        raise ValueError("No independent training scenes; evaluation scenes cannot substitute for training")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "checkpoint.pt").exists() and not resume:
        raise FileExistsError("Use a new output directory or explicit --resume")
    seed_everything(seed)
    num_classes = len(manifest.get("label_ids", taxonomy()["label_ids"]))
    counts, largest = _training_statistics(rows, num_classes)
    if objects < largest:
        raise ValueError(f"Object capacity {objects} is smaller than {largest} training instances")
    example = load_scene(rows[0]["input"])
    config = JointInstanceConfig(example.features.shape[1], num_classes, objects, regions,
                                 hidden_dim, iterations, structure_mode=mode)
    observation_dim = example.observations[0].features.shape[-1] if example.observations else 8
    model = JointInstanceModel(config, ObservationRoleModel(feature_dim=observation_dim)).to(device)
    # Only fixed observation preprocessing is cached, for both paired modes.
    model.observation_model.cache_prepared_groups = True
    execution_optimizations = dict(observation_preprocessing_cache=True,
        cuda_allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default"))
    del example
    model.set_class_prior(counts)
    losses = loss_config or LossConfig(structure_weight=0. if mode == "none" else .25)
    objective = JointInstanceCriterion(losses)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    step, start_epoch, next_position = 0, 0, 0
    training_ids = [r["scene_id"] for r in rows]
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        if (checkpoint["training_scenes"] != training_ids or asdict(JointInstanceConfig(**checkpoint["model_config"])) != asdict(config)
                or checkpoint["seed"] != seed or checkpoint["loss_config"] != asdict(losses)
                or checkpoint.get("evidence_dropout") != [view_dropout, ray_dropout]
                or checkpoint["label_ids"] != manifest.get("label_ids", taxonomy()["label_ids"])):
            raise ValueError("Resume data/model differ from the saved training run")
        step, start_epoch, next_position = checkpoint["step"], checkpoint["epoch"], checkpoint["next_position"]
        if max_steps is not None and step >= max_steps:
            return Path(resume)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        if device.startswith("cuda") and checkpoint.get("cuda_rng"):
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
        del checkpoint
    else:
        # Calibration is training-only; its saved buffers cannot adapt on test scenes.
        calibration = []
        for row in rows:
            scene, targets = load_scene(row["input"]), load_targets(row["target"])
            labels = {**infer_training_role_labels(scene, targets), **targets.role_labels}
            # Calibration needs mask alternatives and image statistics, not every
            # scene's million-point geometry and frozen feature tensor at once.
            empty_long, empty_float = torch.empty(0, dtype=torch.long), torch.empty(0)
            compact = SceneInput(scene.scene_id, scene.physical_scene_id, torch.empty(0, 3),
                torch.empty(0, scene.features.shape[1]),
                RayBundle(empty_long, empty_long, empty_float, empty_float, empty_long), scene.observations)
            calibration.append((compact, labels))
        _calibrate_observations(model.observation_model, calibration, calibration_steps, device)
        del scene, targets, calibration
    history = output / "training.jsonl"
    started = time.monotonic()
    checkpoint_path = output / "checkpoint.pt"
    completed = False
    for epoch in range(start_epoch, epochs):
        # Stable epoch ordering makes the saved cursor sufficient for exact resume.
        order = np.random.default_rng(seed + epoch).permutation(len(rows)).tolist()
        for position, index in enumerate(order):
            if epoch == start_epoch and position < next_position:
                continue
            row = rows[index]
            step_started = time.monotonic()
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            scene, targets = load_scene(row["input"]).to(device), load_targets(row["target"]).to(device)
            if scene.scene_id != row["scene_id"]:
                raise ValueError("Scene input identity differs from split entry")
            scene = augment_evidence(scene, view_dropout, ray_dropout)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            state = model(scene)
            values = objective(model, scene, targets, state)
            if not torch.isfinite(values["total"]):
                raise FloatingPointError(f"Nonfinite loss in {scene.scene_id}")
            values["total"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            record = {"event": "optimizer_step", "step": step, "epoch": epoch, "scene_id": scene.scene_id,
                      "elapsed_seconds": time.monotonic()-started, "gradient_norm": float(grad_norm),
                      "step_seconds": time.monotonic()-step_started,
                      "execution_optimizations": execution_optimizations,
                      **{k: float(v.detach()) for k, v in values.items()}}
            if device.startswith("cuda"):
                record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
            with history.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "model_config": asdict(config), "loss_config": asdict(losses),
                       "execution_optimizations": execution_optimizations,
                       "observation_dim": observation_dim, "step": step, "epoch": epoch,
                       "next_position": position + 1, "seed": seed,
                       "evidence_dropout": [view_dropout, ray_dropout],
                       "diagnostic_every": diagnostic_every,
                       "training_scenes": training_ids, "training_physical_scenes": sorted({r["scene_id"].rsplit("_", 1)[0] for r in rows}),
                       "label_ids": manifest.get("label_ids", taxonomy()["label_ids"]),
                       "class_counts": counts, "protocol": manifest.get("protocol", "diagnostic"),
                       "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                       "python_rng": random.getstate(),
                       "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else None}
            temporary = checkpoint_path.with_suffix(".partial.pt")
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)
            del state, values, scene, targets
            if diagnostic_every and step % diagnostic_every == 0:
                optimizer.zero_grad(set_to_none=True)
                for diagnostic in _training_diagnostics(model, rows, device):
                    record = {"event": "train_diagnostic", "step": step, "epoch": epoch,
                              "elapsed_seconds": time.monotonic()-started, **diagnostic}
                    with history.open("a", encoding="utf8") as stream:
                        stream.write(json.dumps(record) + "\n")
                    print(json.dumps(record), flush=True)
            if max_steps is not None and step >= max_steps:
                completed = True
                break
        if completed:
            break
        next_position = 0
    return checkpoint_path


@torch.no_grad()
def _training_diagnostics(model: JointInstanceModel, rows: list[dict], device: str) -> list[dict]:
    """Measure fixed training inputs, one scene at a time, without augmentation.

    Geometry uses the existing one-to-one evaluator on training Gaussians.
    Class accuracy is macro accuracy over known GT instances under that
    evaluator's positive-overlap, maximum-IoU pairing; unmatched GT is wrong.
    Argmax classes are measured before confidence rejection, while the fixed
    existence threshold is the same 0.5 used by prediction. This is a learning
    diagnostic, not a held-out score or a calibration/threshold selection step.
    """
    was_training = model.training
    cuda_device = torch.device(device).index if device.startswith("cuda") else None
    cuda_devices = [torch.cuda.current_device() if cuda_device is None else cuda_device] if device.startswith("cuda") else []
    records = []
    try:
        model.eval()
        # A diagnostic must not change subsequent evidence augmentation or the
        # random stream restored from the checkpoint just saved by the caller.
        with torch.random.fork_rng(devices=cuda_devices):
            for row in rows:
                scene = load_scene(row["input"]).to(device)
                if scene.scene_id != row["scene_id"]:
                    raise ValueError("Scene input identity differs from training diagnostic entry")
                state = model(scene)
                predictions = freeze_predictions(state, scene_id=scene.scene_id,
                    physical_scene_id=scene.physical_scene_id, existence_threshold=.5, class_threshold=0.)
                class_confidence = state.class_logits.softmax(-1).amax(-1).cpu()
                category_confidence = state.diagnostics["category_confidence"].cpu()
                # Only CPU predictions and K-sized confidence vectors survive
                # while opening training labels or loading the next scene.
                del state, scene
                targets = load_targets(row["target"])
                metrics = evaluate_predictions(predictions, targets, iou_thresholds=(.5,))
                valid = targets.instance_ids >= 0
                foreground = predictions.instance_ids > 0
                active = torch.unique(predictions.instance_ids[valid & foreground]) - 1
                known = [item for item in metrics["instances"] if item["class_id"] >= 0]
                correct = sum(item["prediction_id"] > 0 and item["prediction_class_id"] == item["class_id"]
                              for item in known)
                records.append(dict(scene_id=row["scene_id"], point_domain="training_gaussians",
                    augmented=False, hard_miou=metrics["mean_matched_iou"],
                    recall_0_5=metrics["thresholds"]["0.5"]["recall"],
                    predicted_instances=metrics["predicted_instances"], gt_instances=metrics["gt_instances"],
                    predicted_foreground_fraction=float(foreground[valid].float().mean()) if valid.any() else None,
                    gt_foreground_fraction=float((targets.instance_ids[valid] > 0).float().mean()) if valid.any() else None,
                    foreground_recall=metrics["foreground_recall"],
                    known_class_accuracy=correct / len(known) if known else None,
                    known_class_instances=len(known),
                    class_accuracy_matching="max_sum_iou_positive_overlap_unmatched_wrong_argmax_class",
                    mean_class_confidence=float(class_confidence[active].mean()) if active.numel() else None,
                    mean_category_confidence=float(category_confidence[active].mean()) if active.numel() else None))
                del predictions, targets, metrics, valid, foreground, active, class_confidence, category_confidence
    finally:
        model.train(was_training)
    return records


def _calibrate_observations(observation_model, calibration, steps: int, device: str) -> None:
    if not calibration or not any(labels for _, labels in calibration):
        raise ValueError("Role/noise calibration needs training masks and visible instance labels")
    # The model's calibrator uses annotation-derived roles, never current prediction errors.
    observation_model.calibrate((scene.to(device), {k: v.to(device) for k, v in labels.items()})
                                for scene, labels in calibration)
    optimizer = torch.optim.Adam(observation_model.parameters(), lr=1e-3)
    observation_model.train()
    for step in range(steps):
        scene, labels = calibration[step % len(calibration)]
        if not labels:
            continue
        scene = scene.to(device)
        labels = {k: v.to(device) for k, v in labels.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = observation_model.role_supervision_loss(scene, labels)
        loss.backward()
        optimizer.step()
    observation_model.freeze_calibration(freeze_classifier=False)


def load_model(checkpoint_path: str | Path, device: str = "cpu") -> tuple[JointInstanceModel, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint["model_config"].get("repair_backbone", False):
        from .repaired_observations import RepairedObservationModel
        observation = RepairedObservationModel(feature_dim=checkpoint["observation_dim"])
    else:
        observation = ObservationRoleModel(feature_dim=checkpoint["observation_dim"])
    model = JointInstanceModel(JointInstanceConfig(**checkpoint["model_config"]),
                              observation).to(device)
    model.load_state_dict(checkpoint["model"])
    model.observation_model.freeze_calibration()
    model.eval()
    return model, checkpoint


def predict(checkpoint_path: str | Path, manifest_path: str | Path, output_dir: str | Path,
            *, split: str = "evaluation", device: str = "cpu", mode: str | None = None,
            seed: int = 0, destroy_scale: bool = False, destroy_relations: bool = False,
            class_threshold: float = .5) -> list[Path]:
    manifest = read_manifest(manifest_path)
    model, checkpoint = load_model(checkpoint_path, device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    permutation = torch.randperm(model.config.num_classes, generator=torch.Generator().manual_seed(seed)).to(device) if mode == "shuffled" else None
    paths = []
    for row in manifest.get(split, []):
        if model.config.repair_backbone:
            from .repair_training import load_input
            scene = load_input(row, True, checkpoint["full_image_cache"]).to(device)
        else:
            scene = load_scene(row["input"]).to(device)
        if scene.physical_scene_id in checkpoint["training_physical_scenes"] and split != "train":
            raise ValueError("Cannot evaluate a physical training scene")
        path = output / (scene.scene_id + ".npz")
        if path.exists():
            raise FileExistsError(path)
        with torch.no_grad():
            reference = model(scene) if mode in ("fixed", "shuffled") or destroy_scale or destroy_relations else None
            state = model(scene, structure_mode=mode, class_permutation=permutation,
                          destroy_scale=destroy_scale, destroy_relations=destroy_relations,
                          class_trajectory=None if reference is None else reference.diagnostics["class_trajectory"])
        predictions = freeze_predictions(state, scene_id=scene.scene_id, physical_scene_id=scene.physical_scene_id,
                                         class_threshold=class_threshold)
        save_frozen_predictions(predictions, path)
        # These membership/role diagnostics contain no evaluation labels.
        assigned = predictions.instance_ids.to(state.regions.device)
        region_id = state.regions[torch.arange(len(assigned), device=assigned.device),
                                  (assigned-1).clamp_min(0)].argmax(-1)
        region_id[assigned == 0] = -1
        np.savez_compressed(path.with_name(path.stem + "-latent.npz"),
                            conditional_region=region_id.cpu().numpy().astype(np.int16),
                            class_probabilities=state.class_logits.softmax(-1).cpu().numpy())
        summary = {"scene_id": scene.scene_id, "checkpoint": str(checkpoint_path),
                   "mode": mode or model.config.structure_mode, "destroy_scale": destroy_scale,
                   "class_threshold": class_threshold, "unknown_policy": "retain_instance_below_fixed_confidence_threshold",
                   "destroy_relations": destroy_relations, "class_permutation": None if permutation is None else permutation.tolist(),
                   "roles": {k: v.detach().cpu().tolist() for k, v in state.diagnostics.get("role_posteriors", {}).items()},
                   "feature_source": scene.metadata.get("feature_source"), "gaussians": len(scene.xyz)}
        path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        paths.append(path)
    return paths


def evaluate(manifest_path: str | Path, predictions_dir: str | Path, *, split: str = "evaluation") -> dict:
    """Only this phase opens evaluation annotations, after all predictions exist."""
    manifest = read_manifest(manifest_path)
    root = Path(predictions_dir)
    rows = manifest.get(split, [])
    frozen = {r["scene_id"]: load_frozen_predictions(root / (r["scene_id"] + ".npz")) for r in rows}
    results = {}
    for row in rows:
        predictions = frozen[row["scene_id"]]
        if "mesh_mapping" in row:
            mapping = np.load(row["mesh_mapping"], allow_pickle=False)
            valid = mapping >= 0
            assigned = torch.zeros(len(mapping), dtype=torch.long)
            assigned[valid] = predictions.instance_ids[torch.as_tensor(mapping[valid]).long()]
            predictions = FrozenPredictions(assigned, predictions.class_ids, predictions.scores,
                                            predictions.scene_id, predictions.physical_scene_id)
            target_path = row["mesh_target"]
        else:
            target_path = row["target"]
        results[row["scene_id"]] = evaluate_predictions(predictions, load_targets(target_path))
        export_scannet200(predictions, root / "official", label_ids=manifest.get("label_ids", taxonomy()["label_ids"]))
    report = {"metric_scope": "diagnostic_instance_matching_not_official_AP", "split": split, "scenes": results}
    (root / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report
