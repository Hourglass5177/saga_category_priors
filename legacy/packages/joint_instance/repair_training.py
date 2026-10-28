"""Fixed-budget training-only A/B continuation with fresh optimizers.

No evaluation split is accepted. Source initialization and exact recovery are
separate operations; step zero is a real saved diagnostic, not an optimizer step.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .augmentation import augment_evidence
from .data import read_manifest, load_scene, load_targets
from .evaluation import freeze_predictions, save_frozen_predictions, evaluate_predictions
from .losses import LossConfig, JointInstanceCriterion
from .model import JointInstanceConfig, JointInstanceModel
from .observations import ObservationRoleModel
from .repaired_observations import RepairedObservationModel
from .training import seed_everything

SCENES = {"scene0191_00", "scene0119_00"}


def initialize_model(path, repaired, role_counts, device):
    source = torch.load(path, map_location="cpu", weights_only=False)
    if source["step"] != 1000 or set(source["training_scenes"]) != SCENES:
        raise ValueError("Initialization must be the common 1000-step two-training-scene model")
    config = JointInstanceConfig(**source["model_config"])
    if (config.structure_mode, config.num_objects, config.num_regions, config.hidden_dim, config.iterations) != ("generic", 32, 4, 32, 2):
        raise ValueError("Wrong common generic checkpoint architecture")
    config.repair_backbone = repaired
    obs = RepairedObservationModel() if repaired else ObservationRoleModel(feature_dim=source["observation_dim"])
    model = JointInstanceModel(config, obs)
    if repaired:
        common = {name: value for name, value in source["model"].items() if not name.startswith("observation_model.")}
        missing, unexpected = model.load_state_dict(common, strict=False)
        if unexpected or any(not name.startswith("observation_model.") for name in missing):
            raise ValueError("Initialization omitted a shared backbone parameter")
        obs.initialize_frequencies(torch.tensor(role_counts))
    else:
        model.load_state_dict(source["model"])
        obs.cache_prepared_groups = True
    # No calibration/pretraining on either arm. The source optimizer is ignored.
    return model.to(device), source


def load_input(row, repaired, full_image_cache, view_dropout=0., seed=0):
    scene = load_scene(row["input"])
    if repaired:
        scene.metadata["full_image_cache"] = str(Path(full_image_cache) / scene.scene_id)
    # CPU-only, step-indexed stream is identical for A and B. New head shape,
    # loss counterexamples, diagnostic calls and CUDA scheduling cannot shift it.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        scene = augment_evidence(scene, view_dropout, 0.)
    return scene


def geometry_metrics(predictions, targets):
    metrics = evaluate_predictions(predictions, targets, iou_thresholds=(.5,))
    truth, pred = targets.instance_ids.cpu(), predictions.instance_ids
    objects, background = truth > 0, truth == 0
    metrics["object_surface_omission"] = float(((pred == 0) & objects).sum() / objects.sum().clamp_min(1))
    metrics["wall_floor_pollution"] = float(((pred > 0) & background).sum() / background.sum().clamp_min(1))
    rows = {item["instance_id"]: item for item in metrics["instances"]}
    correct = 0
    for instance in range(1, len(targets.instance_classes)+1):
        selected = truth == instance
        item = rows.get(instance)
        if item is None:
            # Keep an unrepresented object in the report and recall denominator.
            item = dict(instance_id=instance, class_id=int(targets.instance_classes[instance-1]),
                        prediction_id=0, iou=0., unrepresented=True)
            metrics["instances"].append(item)
        assigned = item["prediction_id"]
        matched = int(((pred == assigned) & selected).sum()) if assigned else 0
        correct += matched
        item["surface_points"] = int(selected.sum())
        item["background_omission"] = float(((pred == 0) & selected).sum() / selected.sum().clamp_min(1))
        item["matched_surface_recall"] = matched / max(int(selected.sum()), 1)
    metrics["matched_surface_omission"] = 1 - correct / max(int(objects.sum()), 1)
    metrics["declared_gt_instances"] = len(targets.instance_classes)
    return metrics


@torch.no_grad()
def diagnostics(model, rows, output, step, cache, device, disable_messages=False):
    model.eval()
    repaired = model.config.repair_backbone
    if repaired:
        model.observation_model.disable_messages = disable_messages
    directory = output / "diagnostics" / (f"step-{step:03d}" + ("-messages-off" if disable_messages else ""))
    directory.mkdir(parents=True, exist_ok=True)
    records = {}
    try:
        for row in rows:
            scene = load_input(row, repaired, cache).to(device)
            state = model(scene)
            predictions = freeze_predictions(state, scene_id=scene.scene_id, physical_scene_id=scene.physical_scene_id)
            save_frozen_predictions(predictions, directory / (scene.scene_id + ".npz"))
            visible = scene.features[:, scene.metadata["dense_support_index"]].cpu() > 0
            obs = state.diagnostics.get("observation_diagnostics", {})
            posterior = state.diagnostics.get("role_posteriors", {})
            roles = torch.stack(list(posterior.values())).mean(0).cpu().tolist() if posterior else []
            role_record = dict(mean_role_quality=roles, role_order=["whole", "part", "merged", "noise"] + (["background"] if repaired else []),
                unexplained_valid_observations=float(obs.get("unexplained_valid_observations", 0)),
                feature_coverage=float(visible.float().mean()), messages_disabled=disable_messages)
            # Region entropy reports whether latent parts actually differentiate.
            conditional = state.regions / state.assignment[:, 1:, None].clamp_min(1e-8)
            role_record["region_entropy"] = float((-(conditional * conditional.clamp_min(1e-8).log()).sum(-1)).mean())
            del conditional, state, scene
            targets = load_targets(row["target"])
            metrics = geometry_metrics(predictions, targets)
            metrics.update(role_record)
            metrics["no_evidence_instances"] = [i for i in range(1, len(targets.instance_classes)+1)
                                                if not (visible & (targets.instance_ids == i)).any()]
            records[row["scene_id"]] = metrics
        (directory / "metrics.json").write_text(json.dumps(dict(step=step, scope="training_only", scenes=records), indent=2))
    finally:
        if repaired:
            model.observation_model.disable_messages = False
        model.train()
    return records


def train_pair_arm(manifest_path, output, *, initialize_from=None, resume=None, repaired=False,
                   full_image_cache=None, device="cuda", max_steps=200, learning_rate=3e-4,
                   seed=0, probe=False):
    manifest = read_manifest(manifest_path)
    rows = manifest["train"]
    if (set(r["scene_id"] for r in rows) != SCENES or len(rows) != 2 or
            manifest.get("development") or manifest.get("evaluation")):
        raise ValueError("Repair manifest must contain exactly the two training scenes and no evaluation rows")
    if seed != 0 or learning_rate != 3e-4 or max_steps != 200:
        raise ValueError("The paired protocol fixes seed=0, lr=3e-4 and 200 new optimizer steps")
    if bool(initialize_from) == bool(resume):
        raise ValueError("Choose weight initialization OR exact recovery, not both")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "checkpoint.pt").exists() and not resume:
        raise FileExistsError("Use a new output; previous checkpoints are preserved")
    seed_everything(seed)
    restored = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    if restored:
        if restored.get("experiment") != "backbone_repair" or restored["model_config"].get("repair_backbone", False) != repaired:
            raise ValueError("Recovery checkpoint is not this paired experiment arm")
        initialize_from = restored["initialize_from"]
    preparation = json.loads((Path(full_image_cache).parent / "preparation.json").read_text()) if repaired else {}
    model, source = initialize_model(initialize_from, repaired, preparation.get("role_counts"), device)
    config = LossConfig(**source["loss_config"])
    if repaired:
        config.auto_role_labels = False  # Cached full-image training labels, never inferred from predictions.
    objective = JointInstanceCriterion(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    start = 0
    if restored:
        if restored["training_scenes"] != [r["scene_id"] for r in rows] or restored["label_ids"] != manifest["label_ids"]:
            raise ValueError("Recovery split or taxonomy differs")
        model.load_state_dict(restored["model"])
        optimizer.load_state_dict(restored["optimizer"])
        start = restored["step"]
    def save(step):
        payload = dict(experiment="backbone_repair", initialize_from=str(initialize_from),
            model=model.state_dict(), optimizer=optimizer.state_dict(), model_config=asdict(model.config),
            loss_config=asdict(config), observation_dim=model.observation_model.feature_dim,
            step=step, seed=seed, learning_rate=learning_rate, evidence_dropout=[.2, 0.],
            training_scenes=[r["scene_id"] for r in rows], training_physical_scenes=[r["physical_scene_id"] for r in rows],
            label_ids=manifest["label_ids"], full_image_cache=str(full_image_cache),
            schedule="epoch permutation(seed+epoch), augmentation seed 100000+step; stochastic loss seed 200000+step",
            protocol="training_only_paired_200_steps_fresh_optimizer")
        partial = output / "checkpoint.partial.pt"
        torch.save(payload, partial); partial.replace(output / "checkpoint.pt")
        if step in (0, 50, 100, 150, 200):
            torch.save(payload, output / f"checkpoint-{step:03d}.pt")
    if not probe and not restored:
        save(0)
        diagnostics(model, rows, output, 0, full_image_cache, device)
    total = 2 if probe else max_steps
    for step in range(start, total):
        epoch, position = divmod(step, len(rows))
        # A resource probe covers both complete scenes without missing views.
        index = step if probe else np.random.default_rng(seed+epoch).permutation(len(rows))[position]
        row = rows[int(index)]
        t0 = time.monotonic()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        scene = load_input(row, repaired, full_image_cache, 0. if probe else .2, 100000+step)
        retained = scene.metadata.get("retained_view_indices", list(range(len(scene.metadata["views"]))))
        scene = scene.to(device)
        targets = load_targets(row["target"]).to(device)
        if repaired:
            targets.role_labels = torch.load(Path(full_image_cache).parent / (row["scene_id"]+"-training-role-labels.pt"),
                                             map_location=device, weights_only=True)
        seed_everything(200000+step)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        state = model(scene)
        values = objective(model, scene, targets, state)
        if not torch.isfinite(values["total"]):
            raise FloatingPointError("Nonfinite loss")
        values["total"].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        # Probes do not change either the checkpoint or the formal step count.
        if not probe:
            optimizer.step()
        record = dict(event="resource_probe" if probe else "optimizer_step", step=step+1,
            scene_id=scene.scene_id, retained_views=retained, gradient_norm=float(norm),
            step_seconds=time.monotonic()-t0, **{key: float(value.detach()) for key, value in values.items()})
        if device.startswith("cuda"):
            record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
        with (output / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        print(json.dumps(record), flush=True)
        del state, values, scene, targets
        optimizer.zero_grad(set_to_none=True)
        if not probe:
            save(step+1)
            if (step+1) % 50 == 0:
                diagnostics(model, rows, output, step+1, full_image_cache, device)
                if repaired and step+1 in (150, 200):
                    diagnostics(model, rows, output, step+1, full_image_cache, device, disable_messages=True)
    if probe:
        (output / "probe-passed.json").write_text(json.dumps(dict(finite_gradients=True, scenes=[r["scene_id"] for r in rows],
            formal_steps=0, source_unchanged=True)))
    return output / "checkpoint.pt"
