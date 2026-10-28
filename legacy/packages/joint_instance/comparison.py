"""Compare complete frozen conditions on a shared geometric target domain.

Every condition/scene prediction is loaded before any evaluation annotation.
Conditions use the same declared point ordering and geometry-only mesh mapping.
Uncertain semantic classes remain instance predictions. Scan reconstructions
are grouped by physical scene; no view-wise independence or AP is claimed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_targets, physical_id, read_manifest, taxonomy
from .evaluation import (FrozenPredictions, evaluate_predictions,
                         load_frozen_predictions, pair_evaluation_reports)
from .losses import linear_sum_assignment


_PROTOCOL = "paired_class_agnostic_3d_diagnostics_not_official_ap"
_THRESHOLDS = (0.25, 0.5)
_PAIR_THRESHOLD = 0.5


def _digest_arrays(*arrays) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _mean(values) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _physical_condition_summary(reports: list[dict]) -> dict:
    count = sum(row["gt_instances"] for row in reports)
    matched_iou_sum = sum(sum(instance["iou"] for instance in row["instances"]) for row in reports)
    thresholds = {}
    for threshold in _THRESHOLDS:
        key = f"{threshold:g}"
        tp = sum(row["thresholds"][key]["true_positive"] for row in reports)
        fp = sum(row["thresholds"][key]["false_positive"] for row in reports)
        thresholds[key] = dict(true_positive=tp, false_positive=fp, false_negative=count - tp,
                               recall=tp / count if count else None,
                               precision=tp / (tp + fp) if tp + fp else None)
    return dict(scan_reconstructions=len(reports), scene_ids=[row["scene_id"] for row in reports],
                gt_instance_observations=count,
                unknown_class_gt_instance_observations=sum(row["unknown_class_gt_instances"] for row in reports),
                predicted_instance_observations=sum(row["predicted_instances"] for row in reports),
                unknown_class_prediction_observations=sum(row["unknown_class_prediction_instances"] for row in reports),
                mean_iou=matched_iou_sum / count if count else None, thresholds=thresholds,
                split_gt_observations=sum(row["split_gt_count"] for row in reports),
                merged_prediction_observations=sum(row["merged_prediction_count"] for row in reports))


def _condition_summary(physical: dict[str, dict]) -> dict:
    values = list(physical.values())
    return dict(physical_scenes=len(values), scan_reconstructions=sum(row["scan_reconstructions"] for row in values),
                physical_scene_macro_mean_iou=_mean(row["mean_iou"] for row in values),
                physical_scene_macro_recall={f"{threshold:g}": _mean(
                    row["thresholds"][f"{threshold:g}"]["recall"] for row in values) for threshold in _THRESHOLDS},
                gt_instance_observations=sum(row["gt_instance_observations"] for row in values),
                false_positive_observations={f"{threshold:g}": sum(
                    row["thresholds"][f"{threshold:g}"]["false_positive"] for row in values) for threshold in _THRESHOLDS})


def _false_positive_changes(before: FrozenPredictions, after: FrozenPredictions,
                            valid_points: torch.Tensor, prior: dict, current: dict) -> dict:
    """Track FP masks by geometry, never by slot ID across independently fit models.

    A current FP with no one-to-one overlap match to a prior FP at IoU >= .5 is
    new under this declared diagnostic. Its mask may have existed previously as
    a TP; that is still a new FP error. This is an operational definition, not
    a claim of known cross-condition physical object identity.
    """
    old_ids = torch.tensor(prior["false_positive_prediction_ids"], dtype=torch.long)
    new_ids = torch.tensor(current["false_positive_prediction_ids"], dtype=torch.long)
    old_points, new_points = before.instance_ids[valid_points], after.instance_ids[valid_points]
    old_compact, new_compact = torch.zeros_like(old_points), torch.zeros_like(new_points)
    if old_ids.numel():
        selected = torch.isin(old_points, old_ids)
        old_compact[selected] = torch.searchsorted(old_ids, old_points[selected]) + 1
    if new_ids.numel():
        selected = torch.isin(new_points, new_ids)
        new_compact[selected] = torch.searchsorted(new_ids, new_points[selected]) + 1
    width = new_ids.numel() + 1
    contingency = torch.bincount(old_compact * width + new_compact,
        minlength=(old_ids.numel() + 1) * width).reshape(old_ids.numel() + 1, width)
    intersection = contingency[1:, 1:].double()
    union = contingency[1:].sum(-1)[:, None] + contingency[:, 1:].sum(0)[None] - intersection
    iou = intersection / union.clamp_min(1)
    eligible = iou >= _PAIR_THRESHOLD
    old, new = linear_sum_assignment(-(eligible.to(iou) * (min(iou.shape) + 1) + iou))
    accepted = eligible[old, new]
    carried_old, carried_new = old_ids[old[accepted]], new_ids[new[accepted]]
    added = new_ids[~torch.isin(new_ids, carried_new)]
    removed = old_ids[~torch.isin(old_ids, carried_old)]
    delta = int(new_ids.numel() - old_ids.numel())
    return dict(new_false_positive_count=int(added.numel()), removed_false_positive_count=int(removed.numel()),
                persisting_false_positive_count=int(accepted.sum()), delta_false_positive=delta,
                new_false_positive_ids=added.tolist(), removed_false_positive_ids=removed.tolist(),
                persisting_false_positive_pairs=[dict(baseline_prediction_id=int(a), updated_prediction_id=int(b), iou=float(c))
                    for a, b, c in zip(carried_old, carried_new, iou[old[accepted], new[accepted]])],
                false_positive_tracking_iou_threshold=_PAIR_THRESHOLD)


def _pair_summary(reports: list[dict], before: dict, after: dict) -> dict:
    count_keys = ("improved", "worsened", "rescued", "lost", "new_false_positive_count",
                  "removed_false_positive_count", "persisting_false_positive_count", "delta_false_positive")
    before_recall, after_recall = (row["thresholds"]["0.5"]["recall"] for row in (before, after))
    return dict(scan_reconstructions=len(reports), gt_instance_observations=before["gt_instance_observations"],
                baseline_mean_iou=before["mean_iou"], updated_mean_iou=after["mean_iou"],
                delta_mean_iou=after["mean_iou"] - before["mean_iou"] if before["mean_iou"] is not None else None,
                baseline_recall=before_recall, updated_recall=after_recall,
                delta_recall=after_recall - before_recall if before_recall is not None else None,
                **{key: sum(row[key] for row in reports) for key in count_keys})


def compare_frozen(manifest_path: str | Path, prediction_dirs: dict[str, Path],
                   reference: str, output: Path, split: str = "evaluation") -> dict:
    """Evaluate all supplied frozen conditions without changing any source result.

    Prediction filenames are ``<scene_id>.npz`` in each condition directory and
    use ``joint_instance_predictions_v1``. A legacy result must first be converted
    through a separately verified importer; this function does not infer old
    formats or choose baseline masks using annotations. Use the condition names
    ``category`` and ``generic`` to request their direct pair in addition to all
    comparisons with ``reference``. ``output`` must be new.
    """
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Keep existing comparison results; choose a new output path: {output}")
    if split not in {"train", "development", "evaluation"}:
        raise ValueError("split must be train, development, or evaluation")
    if not prediction_dirs or reference not in prediction_dirs or any(not name for name in prediction_dirs):
        raise ValueError("Provide named prediction directories and an existing reference condition")
    manifest = read_manifest(manifest_path)
    rows = manifest.get(split, [])
    if not rows or len({row["scene_id"] for row in rows}) != len(rows):
        raise ValueError("Comparison needs a nonempty split with unique scene IDs")
    num_classes = len(manifest.get("label_ids", taxonomy()["label_ids"]))
    paths = {name: {row["scene_id"]: Path(directory).resolve() / f"{row['scene_id']}.npz" for row in rows}
             for name, directory in prediction_dirs.items()}
    missing = [str(path) for scene_paths in paths.values() for path in scene_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("All condition/scene predictions must exist before opening GT: " + ", ".join(missing))

    # Barrier 1: load and validate the complete condition x scene grid. No target
    # loader or target archive is opened before this loop finishes successfully.
    frozen, provenance = {}, {}
    for condition, scene_paths in paths.items():
        frozen[condition], provenance[condition] = {}, {}
        for row in rows:
            scene_id = row["scene_id"]
            prediction = load_frozen_predictions(scene_paths[scene_id])
            identity = row.get("physical_scene_id", physical_id(scene_id))
            if prediction.scene_id != scene_id or prediction.physical_scene_id != identity:
                raise ValueError(f"Frozen identity mismatch for {condition}/{scene_id}")
            if (prediction.class_ids >= num_classes).any():
                raise ValueError(f"Frozen classes exceed the manifest vocabulary for {condition}/{scene_id}")
            frozen[condition][scene_id] = prediction
            provenance[condition][scene_id] = dict(path=str(scene_paths[scene_id]),
                prediction_points=prediction.instance_ids.numel(),
                frozen_payload_sha256=_digest_arrays(prediction.instance_ids.numpy(),
                    prediction.class_ids.numpy(), prediction.scores.numpy()))

    # Barrier 2: geometry-only transfers are also validated for all conditions
    # before annotation reads. -1 correspondence always yields background; it
    # cannot remove a poorly reconstructed GT object from the mesh denominator.
    geometry = {}
    for row in rows:
        scene_id = row["scene_id"]
        sizes = {prediction[scene_id].instance_ids.numel() for prediction in frozen.values()}
        if len(sizes) != 1:
            raise ValueError(f"Conditions disagree on the shared prediction point domain for {scene_id}")
        if "mesh_mapping" not in row:
            geometry[scene_id] = dict(domain="shared_prediction_points", points=next(iter(sizes)))
            continue
        if "mesh_target" not in row:
            raise ValueError(f"mesh_mapping requires mesh_target for {scene_id}")
        mapping = np.load(row["mesh_mapping"], allow_pickle=False)
        if mapping.ndim != 1 or not np.issubdtype(mapping.dtype, np.integer) or (mapping < -1).any():
            raise ValueError(f"Invalid integer mesh-to-prediction mapping for {scene_id}")
        if mapping.size and mapping.max() >= next(iter(sizes)):
            raise ValueError(f"Mesh correspondence exceeds prediction point domain for {scene_id}")
        represented = torch.from_numpy(mapping >= 0)
        index = torch.from_numpy(mapping[mapping >= 0].astype(np.int64, copy=False))
        for condition in frozen:
            prediction = frozen[condition][scene_id]
            assigned = torch.zeros(mapping.size, dtype=torch.long)
            assigned[represented] = prediction.instance_ids[index]
            frozen[condition][scene_id] = FrozenPredictions(assigned, prediction.class_ids, prediction.scores,
                                                           prediction.scene_id, prediction.physical_scene_id)
        geometry[scene_id] = dict(domain="official_mesh_vertices", points=int(mapping.size),
            mapping_path=str(row["mesh_mapping"]), mapping_sha256=_digest_arrays(mapping),
            unrepresented_vertices=int((mapping < 0).sum()))

    # Required pair directions. If generic is already the reference, the
    # category-vs-generic pair is shared rather than duplicated.
    pair_specs = {(reference, name): ["versus_reference"] for name in prediction_dirs if name != reference}
    if "category" in prediction_dirs and "generic" in prediction_dirs:
        pair_specs.setdefault(("generic", "category"), []).append("category_versus_generic")
    conditions = {name: {"scenes": {}} for name in prediction_dirs}
    pairs = {}
    for (baseline, updated), reasons in pair_specs.items():
        key = f"{updated}_vs_{baseline}"
        if key in pairs:
            raise ValueError("Condition names produce ambiguous pair keys; choose simpler distinct names")
        pairs[key] = dict(baseline=baseline, updated=updated, purposes=reasons, scenes={})
    denominators, physical_groups = {}, {}
    for row in rows:
        scene_id, identity = row["scene_id"], physical_id(row["scene_id"])
        physical_groups.setdefault(identity, []).append(scene_id)
        target_path = row["mesh_target"] if "mesh_mapping" in row else row["target"]
        targets = load_targets(target_path)
        for name in conditions:
            conditions[name]["scenes"][scene_id] = evaluate_predictions(frozen[name][scene_id], targets,
                                                                        iou_thresholds=_THRESHOLDS)
        reference_report = conditions[reference]["scenes"][scene_id]
        denominators[scene_id] = {key: reference_report[key] for key in (
            "num_points", "valid_points", "ignored_points", "gt_instances", "unknown_class_gt_instances")}
        denominators[scene_id]["target_path"] = str(target_path)
        for pair in pairs.values():
            baseline, updated = pair["baseline"], pair["updated"]
            prior, current = (conditions[name]["scenes"][scene_id] for name in (baseline, updated))
            paired = pair_evaluation_reports(prior, current, iou_threshold=_PAIR_THRESHOLD)
            # Scene reports already live once under conditions; keep paired
            # output compact and retain per-GT deltas/rescues/losses here.
            paired.pop("baseline"); paired.pop("updated")
            fp = _false_positive_changes(frozen[baseline][scene_id], frozen[updated][scene_id],
                targets.instance_ids.cpu() >= 0, prior["thresholds"]["0.5"], current["thresholds"]["0.5"])
            if paired["delta_false_positive"] != fp["delta_false_positive"]:
                raise AssertionError("FP change bookkeeping differs from fixed-domain evaluation")
            pair["scenes"][scene_id] = dict(paired, **fp)

    for condition in conditions.values():
        condition["physical_scenes"] = {identity: _physical_condition_summary(
            [condition["scenes"][scene_id] for scene_id in scenes]) for identity, scenes in physical_groups.items()}
        condition["summary"] = _condition_summary(condition["physical_scenes"])
    for pair in pairs.values():
        pair["physical_scenes"] = {identity: _pair_summary([pair["scenes"][scene_id] for scene_id in scenes],
            conditions[pair["baseline"]]["physical_scenes"][identity],
            conditions[pair["updated"]]["physical_scenes"][identity]) for identity, scenes in physical_groups.items()}
        groups = list(pair["physical_scenes"].values())
        counts = ("improved", "worsened", "rescued", "lost", "new_false_positive_count",
                  "removed_false_positive_count", "persisting_false_positive_count", "delta_false_positive")
        pair["summary"] = dict(physical_scenes=len(groups),
            physical_scene_macro_delta_mean_iou=_mean(row["delta_mean_iou"] for row in groups),
            physical_scene_macro_delta_recall=_mean(row["delta_recall"] for row in groups),
            **{key: sum(row[key] for row in groups) for key in counts})
    report = dict(schema="joint_instance_frozen_comparison_v1", protocol=_PROTOCOL,
        manifest_path=str(manifest_path), split=split, reference=reference,
        category_generic_pair="category_vs_generic" if "category" in conditions and "generic" in conditions else None,
        evaluation_unit="physical_scene_id", uncertainty="not_estimated_no_view_resampling",
        aggregation="GT-instance-weighted within physical scene; physical-scene-equal-weight macro means across scenes",
        count_unit="instance_observations_across_scan_reconstructions_not_unique_physical_objects",
        pairing=dict(iou_threshold=_PAIR_THRESHOLD, mean_iou="maximum_sum_IoU_one_to_one_matching",
                     recall_and_rescue="maximum_true_positive_count_then_IoU_one_to_one_matching",
                     new_false_positive="updated_FP_without_one_to_one_baseline_FP_mask_IoU_at_least_0.5"),
        all_predictions_loaded_before_targets=True, predictions=provenance, geometry_transfer=geometry,
        fixed_denominators=denominators, conditions=conditions, comparisons=pairs)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects an existing result produced concurrently.
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare frozen scene predictions; paired geometric diagnostics, not AP")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--condition", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "development", "evaluation"), default="evaluation")
    args = parser.parse_args()
    directories = {}
    for value in args.condition:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in directories:
            parser.error("Each --condition must be a unique NAME=PATH")
        directories[name] = Path(path)
    report = compare_frozen(args.manifest, directories, args.reference, args.output, args.split)
    print(json.dumps({"output": str(args.output), "protocol": report["protocol"],
                      "comparisons": {name: row["summary"] for name, row in report["comparisons"].items()}}, indent=2))


if __name__ == "__main__":
    main()
