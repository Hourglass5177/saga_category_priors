"""Repeat the fixed automatic table case with GenIA's default fitting budget.

Only fit_steps changes from the two-step startup case. This diagnoses fitting,
not category-prior gains. No evaluation annotations enter the fitted input.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from torch.nn import functional as F

from category_priors.instance_formation.data import load_scene_views
from category_priors.instance_formation.genia_adapter import (
    GenIABackend, GenIAFitConfig, _resize_scalar,
)

SCENE = "scene0191_00"
FRAMES = [0, 40]
SEGMENT_ID = 5
EVIDENCE_SIZE = (64, 64)


def file_record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def prepare_input(args):
    native_path = args.native_prediction / "native-segments.json"
    native = json.loads(native_path.read_text(encoding="utf-8"))
    if native["scene_id"] != SCENE or native["frames"] != FRAMES:
        raise ValueError("Use the original scene0191_00 native prediction for frames 0 and 40")
    segment = next((row for row in native["segments"] if int(row["id"]) == SEGMENT_ID), None)
    if segment is None or native["class_names"][int(segment["category_id"])] != "table":
        raise ValueError("The original automatic table segment 5 is absent; do not reselect an object")
    scene = args.data / SCENE / "scene.json"
    metadata = json.loads(scene.read_text(encoding="utf-8"))
    by_frame = {row["frame_index"]: i for i, row in enumerate(metadata["frames"])}
    views, _ = load_scene_views(scene, indices=[by_frame[i] for i in FRAMES],
                                long_side=512, annotations=False)
    if any(key.startswith("pan_") for view in views for key in view):
        raise ValueError("Diagnostic fitting must not receive annotation tensors")
    probabilities, masks, records = [], [], [file_record(native_path), file_record(scene)]
    confidence_sum = 0.
    for frame, view in zip(FRAMES, views):
        path = args.native_prediction / f"native-{frame:06d}.npz"
        with np.load(path, allow_pickle=False) as record:
            ids, confidence = record["instance_ids"].copy(), record["confidence"].copy()
        if ids.shape != view["image"].shape[:2] or confidence.shape != ids.shape:
            raise ValueError(f"Native masks do not align with frame {frame}")
        if not np.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 1).any():
            raise ValueError(f"Invalid native confidence in frame {frame}")
        mask = ids == SEGMENT_ID
        masks.append(torch.from_numpy(mask.astype(np.float32)))
        confidence_sum += float(confidence[mask & view["valid_depth"].numpy()].sum())
        probabilities.append(torch.from_numpy(np.where(mask, confidence, 1e-4)))
        row = metadata["frames"][by_frame[frame]]
        records.extend([file_record(path), file_record(scene.parent / row["image"]),
                        file_record(scene.parent / row["depth"])])
    if confidence_sum <= 0:
        raise ValueError("The fixed table has no observed support")
    probabilities = torch.stack(probabilities).float().clamp(1e-4, 1 - 1e-4)
    probabilities = F.interpolate(probabilities[:, None], EVIDENCE_SIZE, mode="area")[:, 0]
    logits = torch.logit(probabilities.clamp(1e-4, 1 - 1e-4))[None]
    targets = torch.stack([_resize_scalar(mask, EVIDENCE_SIZE) >= .5 for mask in masks])
    depths, fractions = [], []
    for view in views:
        valid = view["valid_depth"].float()
        fraction = _resize_scalar(valid, EVIDENCE_SIZE)
        depths.append(_resize_scalar(view["depthmap"] * valid, EVIDENCE_SIZE) / fraction.clamp_min(1e-8))
        fractions.append(fraction)
    return views, logits, targets, torch.stack(depths), torch.stack(fractions), {
        "scene": SCENE, "frames": FRAMES, "segment_id": SEGMENT_ID, "category": "table",
        "source": "native_pretrained_panst3r_v2_automatic_mask", "annotations_loaded": False,
        "observed_confidence_sum": confidence_sum, "files": records,
    }


def visibility_diagnostic(arrays, targets, observed_depth, valid_fraction, margin):
    target = targets.numpy()
    known = valid_fraction.numpy() > 0
    observed = observed_depth.numpy()
    rows = []
    for i, frame in enumerate(FRAMES):
        alpha, depth = arrays["alpha"][0, i], arrays["depth"][0, i]
        weight = arrays["observation_weight"][0, i]
        raw = alpha >= .5
        occluded = known[i] & (depth > observed[i] + margin)
        visible = raw & known[i] & ~occluded
        target_known = target[i] & known[i]
        overlap = raw & target_known
        union = visible | target_known
        error = depth - observed[i]
        rows.append({
            "frame": frame, "native_target_known_pixels": int(target_known.sum()),
            "render_alpha_pixels": int(raw.sum()), "occluded_alpha_pixels": int((raw & occluded).sum()),
            "visible_known_alpha_pixels": int(visible.sum()),
            "visible_native_target_intersection": int((visible & target_known).sum()),
            "visible_native_target_iou": float((visible & target_known).sum() / max(1, union.sum())),
            "median_depth_error_on_native_overlap_m": float(np.median(error[overlap])) if overlap.any() else None,
            "mean_absolute_depth_error_on_native_overlap_m": float(np.mean(np.abs(error[overlap]))) if overlap.any() else None,
            "positive_observation_weight_alpha_pixels": int((raw & (weight > 0)).sum()),
            "observation_weight_mass_on_alpha": float(weight[raw].sum()),
        })
    return {"resolution": list(EVIDENCE_SIZE), "depth_margin_m": margin, "alpha_threshold": .5,
            "target": "automatic_native_mask_not_GT", "unknown_depth_excluded_from_visible_comparison": True,
            "frames": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstreams", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Prepared instance-formation model root")
    parser.add_argument("--data", type=Path, required=True, help="Prepared ScanNet scene directory")
    parser.add_argument("--native-prediction", type=Path, required=True, help="Original two-view native CPU output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Validate inputs/configuration on CPU without fitting")
    args = parser.parse_args(argv)
    for name in ("upstreams", "models", "data", "native_prediction", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.check_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    environment = args.models / "environment.json"
    if environment.is_file():
        os.environ.update(json.loads(environment.read_text(encoding="utf-8")))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    config = GenIAFitConfig(
        source_root=str(args.upstreams / "GenIA"), sam3d_source=str(args.upstreams / "sam-3d-objects"),
        checkpoint_dir=str(args.models / "sam3d/checkpoints"), output_dir=str(args.output / "fits"),
        num_candidates=1, stage1_steps=25, stage2_steps=25, seed=0, device="cuda",
    )  # fit_steps intentionally inherits the formal default (currently 100).
    for path in [args.upstreams / "GenIA/core/inference.py",
                 args.upstreams / "sam-3d-objects/sam3d_objects/pipeline/inference_pipeline.py",
                 args.models / "sam3d/checkpoints/pipeline.yaml"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    views, logits, targets, depth, valid_fraction, inputs = prepare_input(args)
    args.output.mkdir(parents=True, exist_ok=True)
    run = {"purpose": "fit_budget_diagnostic", "training": False, "evaluation": False,
           "category_prior_gain_experiment": False, "comparison": "startup_fit_steps_2_to_formal_default",
           "only_changed_fit_parameter": "fit_steps", "reference_fit_steps": 2,
           "config": asdict(config), "inputs": inputs}
    if args.check_only:
        run.update(phase="inputs_ready", cuda_initialized=torch.cuda.is_initialized(), gpu_execution=False)
        if run["cuda_initialized"]:
            raise RuntimeError("CPU-only checking unexpectedly initialized CUDA")
        (args.output / "input-check.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        print(json.dumps(run, indent=2))
        return run
    (args.output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "input-observations.npz", native_target=targets.numpy(),
                        member_probabilities=logits.sigmoid().numpy(), observed_depth=depth.numpy(),
                        valid_depth_fraction=valid_fraction.numpy(),
                        rgb=np.stack([view["image"] for view in views]),
                        intrinsics=np.stack([view["camera_intrinsics"].numpy() for view in views]),
                        camera_poses=np.stack([view["camera_pose"].numpy() for view in views]))
    status = {"started": time.time(), "purpose": run["purpose"], "phase": "generation_and_fit",
              "fit_steps": config.fit_steps, "seed": 0, "candidate_count": 1}
    def update(**values):
        status.update(values, updated=time.time())
        (args.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status), flush=True)
    update()
    try:
        result = GenIABackend(config).fit_objects(views, logits.to(config.device), iteration=0,
                                                object_ids=[SEGMENT_ID])
        fields = ["rgb", "alpha", "depth", "observation_weight", "photometric_error", "depth_error",
                  "candidate_weights", "candidate_losses", "selected_candidates"]
        arrays = {key: getattr(result, key).detach().cpu().numpy() for key in fields}
        np.savez_compressed(args.output / "evidence.npz", **arrays)
        if not all(np.isfinite(value).all() for value in arrays.values()):
            raise RuntimeError("The fitted result contains nonfinite values")
        if int(arrays["selected_candidates"][0]) < 0 or float(arrays["alpha"].max()) <= 0:
            raise RuntimeError("The automatic table did not produce a real rendered candidate")
        diagnostic = visibility_diagnostic(arrays, targets, depth, valid_fraction, config.depth_margin)
        (args.output / "visibility-diagnostic.json").write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
        update(phase="complete", provenance=result.provenance, fitted_objects=result.fitted_objects,
               candidate_losses=arrays["candidate_losses"].tolist(), visibility=diagnostic, finished=time.time())
        return status
    except Exception as error:
        update(phase="failed", error=repr(error), finished=time.time())
        raise


if __name__ == "__main__":
    main()
