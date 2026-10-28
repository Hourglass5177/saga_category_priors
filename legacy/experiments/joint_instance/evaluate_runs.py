"""Score both completed training conditions, then the original DEV2 diagnostics.

This entry point performs CPU evaluation only. All four C/G prediction files
and their prediction-completion records are checked before evaluation labels
are opened. Two evaluation scenes remain a pilot, not a 200-class benchmark.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import hashlib
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from category_priors.joint_instance.comparison import compare_frozen
from category_priors.joint_instance.data import physical_id, prepare_targets, read_manifest, taxonomy
from category_priors.joint_instance.evaluation import export_scannet200, load_frozen_predictions
from category_priors.joint_instance.official_evaluation import run_official
from experiments.joint_instance.evaluate_diagnostics import run as run_diagnostics
from experiments.joint_instance.import_baseline import LEGACY_ROOT, SCENES


def _write(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _frozen_inputs(root: Path, manifest: dict) -> tuple[dict, dict, dict]:
    rows = manifest.get("evaluation", [])
    if len(rows) != 2 or {row["scene_id"] for row in rows} != set(SCENES):
        raise ValueError("This pilot runner requires both original DEV2 evaluation scenes")
    if manifest.get("label_ids") != taxonomy()["label_ids"]:
        raise ValueError("The complete ordered ScanNet200 vocabulary is required")
    directories = {"B0": root / "original-b0", **{mode: root / "predictions" / mode for mode in ("generic", "category")}}
    required = [directories[name] / f"{sid}.npz" for name in directories for sid in SCENES]
    required += [directories[mode] / f"{sid}.json" for mode in ("generic", "category") for sid in SCENES]
    required += [root / "training" / mode / "checkpoint.pt" for mode in ("generic", "category")]
    required += [directories["B0"] / "import.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("All C/G inference outputs must finish before reading evaluation GT: " + ", ".join(missing))
    frozen = {name: {sid: load_frozen_predictions(directory / f"{sid}.npz") for sid in SCENES}
              for name, directory in directories.items()}
    records, thresholds = {}, set()
    for name, scenes in frozen.items():
        records[name] = {}
        for sid, prediction in scenes.items():
            if prediction.scene_id != sid or prediction.physical_scene_id != physical_id(sid):
                raise ValueError(f"Frozen scene identity mismatch: {name}/{sid}")
            if (prediction.class_ids >= 200).any():
                raise ValueError(f"Frozen class indices exceed ScanNet200: {name}/{sid}")
            if name == "B0":
                continue
            summary = json.loads((directories[name] / f"{sid}.json").read_text(encoding="utf-8"))
            expected_checkpoint = root / "training" / name / "checkpoint.pt"
            if (summary["scene_id"] != sid or summary["mode"] != name
                    or Path(summary["checkpoint"]).resolve() != expected_checkpoint
                    or summary["gaussians"] != prediction.instance_ids.numel()
                    or summary.get("destroy_scale") or summary.get("destroy_relations")
                    or summary.get("class_permutation") is not None):
                raise ValueError(f"Prediction completion record does not describe the main {name} run: {sid}")
            thresholds.add(float(summary["class_threshold"]))
            records[name][sid] = {key: summary[key] for key in ("checkpoint", "mode", "class_threshold", "gaussians")}
    if len(thresholds) != 1:
        raise ValueError("Both conditions/scenes must use the same prediction-only semantic confidence threshold")
    for sid in SCENES:
        if len({scenes[sid].instance_ids.numel() for scenes in frozen.values()}) != 1:
            raise ValueError(f"B0 and both conditions must preserve the same full Gaussian ordering: {sid}")
    return directories, frozen, records


def evaluate_runs(root: Path, manifest_path: Path, dataset_root: Path, legacy_root: Path,
                  evaluator_path: Path | None = None, *, resume: bool = False) -> dict:
    root, manifest_path = root.resolve(), manifest_path.resolve()
    cached_evaluators = sorted((root / "evaluator").glob("*/BenchmarkScripts/3d_evaluation/evaluate_semantic_instance.py"))
    if evaluator_path is None and len(cached_evaluators) == 1:
        evaluator_path = cached_evaluators[0]
    manifest = read_manifest(manifest_path)
    directories, frozen, completed = _frozen_inputs(root, manifest)
    comparison_path = root / "comparison.json"
    diagnostics_path = root / "comparison-diagnostics"
    official_root = root / "official"
    evaluation_manifest = root / "evaluation-manifest.json"
    context_path = root / "evaluation-resume-context.json"
    def fingerprint(path):
        path = Path(path).resolve()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return dict(path=str(path), sha256=digest.hexdigest())
    context = dict(manifest=fingerprint(manifest_path), dataset_root=str(dataset_root.resolve()),
        legacy_root=str(legacy_root.resolve()), evaluator_path=str(evaluator_path.resolve()) if evaluator_path else None,
        predictions={name: {sid: fingerprint(directory / f"{sid}.npz") for sid in SCENES}
                     for name, directory in directories.items()}, completion=completed)
    existing = any(path.exists() for path in (comparison_path, diagnostics_path, official_root, evaluation_manifest))
    if existing:
        if not resume:
            raise FileExistsError("Existing evaluation artifacts require explicit --resume")
        if not context_path.is_file() or json.loads(context_path.read_text(encoding="utf-8")) != context:
            raise ValueError("Resume requires the identical frozen prediction grid, manifest and source paths")
        # Conservative recovery boundary: the complete scene/AP result must be
        # committed before diagnostics can resume. Never rebuild labels here.
        if not comparison_path.is_file():
            raise ValueError("Resume needs a completed comparison.json; preserve the partial preparation artifacts")
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        if comparison.get("prediction_completion") != completed or "official_evaluation" not in comparison:
            raise ValueError("Scene comparison/AP stage was not committed; refusing to change its evaluation scope")
        expected_targets = comparison.get("resume_target_files")
        if not expected_targets or [fingerprint(row["path"]) for row in expected_targets] != expected_targets:
            raise ValueError("Prepared evaluation target files changed since comparison")
        official = comparison["official_evaluation"]
        if official.get("status") != "complete" or set(official.get("conditions", {})) != set(directories):
            raise ValueError("Resume boundary requires all three AP conditions complete")
        for name, result in official["conditions"].items():
            report = json.loads(Path(result["result"]).read_text(encoding="utf-8"))
            if (report.get("metrics") != result["metrics"] or set(report["scenes"]) != set(SCENES)
                    or Path(report["prediction_directory"]).resolve() != (official_root / name).resolve()):
                raise ValueError("Completed AP report does not match this frozen evaluation")
        del frozen
        return _finish_diagnostics(comparison, comparison_path, diagnostics_path, legacy_root, directories, resume=True)
    if context_path.exists():
        if not resume or json.loads(context_path.read_text(encoding="utf-8")) != context:
            raise ValueError("Existing evaluation context differs or needs explicit --resume")
    else:
        _write(context_path, context)

    # The whole prediction grid has passed the barrier above. This is the first
    # stage that opens evaluation instance/category annotations. The existing
    # target builder keeps every mesh GT object, including those unsupported by
    # Gaussians and those with an unknown semantic class. Wall/floor are bg.
    evaluation = deepcopy(manifest)
    evaluation["evaluation"] = []
    for row in manifest["evaluation"]:
        target = root / "targets" / (row["scene_id"] + ".npz")
        prepared = prepare_targets(row["input"], dataset_root / "scans",
                                   dataset_root / "scannetv2-labels.combined.tsv", target)
        if prepared["scene_id"] != row["scene_id"] or prepared["physical_scene_id"] != physical_id(row["scene_id"]):
            raise ValueError("Prepared evaluation labels have the wrong scene identity")
        evaluation["evaluation"].append({**row, **prepared})
    _write(evaluation_manifest, evaluation)
    comparison = compare_frozen(evaluation_manifest, directories, "B0", comparison_path)
    comparison.update(
        scope="two_training_scene_two_evaluation_scene_pilot_not_full_ScanNet200_generalization",
        annotation_scope="complete_ScanNet200_scene_aggregations; wall_floor_background; unknown_class_and_unrepresented_GT_retained",
        original_training_manifest=str(manifest_path), prediction_completion=completed,
        prepared_evaluation_instances={row["scene_id"]: dict(instances=row["instances"],
            unrepresented_on_training_style_gaussian_targets=row["unrepresented_instances"])
            for row in evaluation["evaluation"]},
        legacy_diagnostics=dict(status="pending", output=str(diagnostics_path)))

    # Export all three conditions under the same official mesh mapping. The
    # upstream evaluator needs a dedicated GT subset with scene_id.txt names.
    gt_root = official_root / "gt"
    gt_root.mkdir(parents=True)
    for row in evaluation["evaluation"]:
        shutil.copyfile(row["official_gt"], gt_root / (row["scene_id"] + ".txt"))
        mapping = np.load(row["mesh_mapping"], allow_pickle=False)
        for name, scenes in frozen.items():
            export_scannet200(scenes[row["scene_id"]], official_root / name,
                              label_ids=evaluation["label_ids"], point_indices=mapping)
    del frozen
    official = dict(protocol="scannet200_protocol_adapter", official_server_result=False,
                    scope="same_two_evaluation_scenes_only; 198_object_classes_excluding_wall_floor; not_full_benchmark",
                    evaluator_path=str(evaluator_path) if evaluator_path is not None else None, conditions={})
    if evaluator_path is None or not evaluator_path.is_file():
        official.update(status="unavailable", metrics=None,
                        reason="No explicit or unique cached ScanNet evaluator is available. AP was not computed; no download was attempted.",
                        cached_candidates=[str(path) for path in cached_evaluators])
    else:
        for name in directories:
            try:
                report = run_official(official_root / name, gt_root, evaluator_path, official_root / f"{name}-ap.json")
                official["conditions"][name] = dict(status="complete", result=str(official_root / f"{name}-ap.json"),
                                                    metrics=report["metrics"])
            except Exception as exc:
                # External source/dependency failures must not suppress the
                # already frozen 38-GT/15-case comparison or invent AP values.
                official["conditions"][name] = dict(status="failed", metrics=None,
                                                    error=f"{type(exc).__name__}: {exc}")
        official["status"] = "complete" if all(row["status"] == "complete" for row in official["conditions"].values()) else "incomplete"
    comparison["official_evaluation"] = official
    comparison["resume_target_files"] = [fingerprint(evaluation_manifest)] + [
        fingerprint(row[key]) for row in evaluation["evaluation"]
        for key in ("target", "mesh_target", "mesh_mapping", "official_gt")]
    _write(comparison_path, comparison)
    print(json.dumps({"stage": "complete_scene_comparison", "comparison": str(comparison_path),
                      "official_status": official["status"]}), flush=True)

    return _finish_diagnostics(comparison, comparison_path, diagnostics_path, legacy_root, directories, resume=False)


def _finish_diagnostics(comparison, comparison_path, diagnostics_path, legacy_root, directories, *, resume):
    diagnostic = run_diagnostics(legacy_root, directories["B0"],
        {name: directories[name] for name in ("generic", "category")}, diagnostics_path, minimum_iou=.01, resume=resume)
    comparison["legacy_diagnostics"].update(status="complete", gt_count=diagnostic["gt_count"],
        local_count=diagnostic["local_count"], tail_count=diagnostic["tail_count"])
    _write(comparison_path, comparison)
    return dict(comparison=str(comparison_path), diagnostic_index=str(diagnostics_path / "index.html"),
                scope=comparison["scope"],
                conditions={name: row["summary"] for name, row in comparison["conditions"].items()},
                paired={name: row["summary"] for name, row in comparison["comparisons"].items()},
                official_evaluation=comparison["official_evaluation"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("/saga-validation/joint-instance"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=Path("/root/autodl-tmp/saga/data/scannet-minimal"))
    parser.add_argument("--legacy-root", type=Path, default=Path(LEGACY_ROOT))
    parser.add_argument("--evaluator-path", type=Path,
                        help="Existing external evaluator; defaults to the unique source under run-root/evaluator; never downloaded here")
    parser.add_argument("--resume", action="store_true", help="Resume diagnostics from an identical completed scene comparison and all three AP results")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = evaluate_runs(args.run_root, args.manifest or args.run_root / "manifest.json",
                           args.dataset_root, args.legacy_root, args.evaluator_path, resume=args.resume)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
