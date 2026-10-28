"""Freeze predictions first; evaluate labels and export benchmark inputs later.

The metrics here are paired, class-agnostic 3D diagnostics, NOT official AP.
``export_scannet200`` writes the prediction text format consumed by ScanNet's
official instance evaluator, whose class mapping and script are external inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from .losses import linear_sum_assignment
from .types import InstanceState, SceneTargets


@dataclass(frozen=True)
class FrozenPredictions:
    """CPU snapshot. IDs: 0 background, 1..K slots; class IDs are 0-based/-1.

    Slot IDs are not semantic IDs. Empty and unknown-class slots are retained in
    the arrays; neither freezing nor evaluation needs a GT instance vocabulary.
    """

    instance_ids: Tensor
    class_ids: Tensor
    scores: Tensor
    scene_id: str = ""
    physical_scene_id: str = ""

    def __post_init__(self) -> None:
        ids = self.instance_ids.detach().to(device="cpu", dtype=torch.long).clone()
        classes = self.class_ids.detach().to(device="cpu", dtype=torch.long).clone()
        scores = self.scores.detach().to(device="cpu", dtype=torch.float32).clone()
        if ids.ndim != 1 or classes.ndim != 1 or scores.shape != classes.shape:
            raise ValueError("frozen predictions require point IDs and equally sized slot classes/scores")
        if (ids < 0).any() or (ids.numel() and int(ids.max()) > classes.numel()):
            raise ValueError("prediction IDs must be background 0 or positive slot IDs 1..K")
        if (classes < -1).any() or not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("invalid contiguous class IDs or confidence probabilities")
        object.__setattr__(self, "instance_ids", ids)
        object.__setattr__(self, "class_ids", classes)
        object.__setattr__(self, "scores", scores)


def freeze_predictions(state: InstanceState, *, scene_id: str = "",
                       physical_scene_id: str = "", existence_threshold: float = 0.5,
                       class_threshold: float = 0.0) -> FrozenPredictions:
    """Finalize ownership using prediction-only thresholds; never consumes GT.

    Rejected object slots become background. Their points are not reassigned to
    a lower-ranked competing object after thresholding. Low class confidence
    creates an unknown-class instance, not a deleted instance.
    """
    if not 0 <= existence_threshold <= 1 or not 0 <= class_threshold <= 1:
        raise ValueError("confidence thresholds must be in [0, 1]")
    assignment = state.assignment.detach().cpu()
    if assignment.ndim != 2 or assignment.shape[1] < 1:
        raise ValueError("assignment must include a background column")
    if not torch.isfinite(assignment).all() or (assignment < 0).any():
        raise ValueError("assignment must contain finite nonnegative probabilities")
    if not torch.allclose(assignment.sum(-1), torch.ones(assignment.shape[0]), atol=1e-4, rtol=1e-4):
        raise ValueError("assignment rows must sum to one")
    k = assignment.shape[1] - 1
    existence = state.existence_logits.detach().cpu().reshape(-1).sigmoid()
    if existence.numel() != k or state.class_logits.shape[0] != k:
        raise ValueError("prediction heads disagree on slot count")
    class_probabilities = state.class_logits.detach().cpu().softmax(-1)
    if not torch.isfinite(class_probabilities).all() or not torch.isfinite(existence).all():
        raise ValueError("prediction logits contain non-finite values")
    class_confidence, classes = class_probabilities.max(-1)
    classes = classes.clone()
    classes[class_confidence < class_threshold] = -1
    ids = assignment.argmax(-1)
    foreground = ids > 0
    if k:
        ids[foreground & (existence[(ids - 1).clamp_min(0)] < existence_threshold)] = 0
    scores = torch.zeros(k, dtype=assignment.dtype)
    for slot in range(k):
        selected = ids == slot + 1
        if selected.any():
            scores[slot] = existence[slot] * class_confidence[slot] * assignment[selected, slot + 1].mean()
    return FrozenPredictions(ids, classes, scores, scene_id, physical_scene_id)


def save_frozen_predictions(predictions: FrozenPredictions, path: str | Path) -> Path:
    """Persist only numeric predictions plus provenance; no pickle or labels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, schema=np.array("joint_instance_predictions_v1"),
                            instance_ids=predictions.instance_ids.numpy(),
                            class_ids=predictions.class_ids.numpy(),
                            scores=predictions.scores.numpy(),
                            scene_id=np.array(predictions.scene_id),
                            physical_scene_id=np.array(predictions.physical_scene_id))
    return path


def load_frozen_predictions(path: str | Path) -> FrozenPredictions:
    with np.load(path, allow_pickle=False) as values:
        if str(values["schema"].item()) != "joint_instance_predictions_v1":
            raise ValueError("unsupported frozen prediction schema")
        return FrozenPredictions(torch.from_numpy(values["instance_ids"].copy()),
                                 torch.from_numpy(values["class_ids"].copy()),
                                 torch.from_numpy(values["scores"].copy()),
                                 str(values["scene_id"].item()),
                                 str(values["physical_scene_id"].item()))


def _evaluation_table(predictions: FrozenPredictions, targets: SceneTargets):
    truth = targets.instance_ids.detach().cpu().long()
    if truth.shape != predictions.instance_ids.shape:
        raise ValueError("evaluation requires identical, explicit point/vertex ordering")
    if (truth < -1).any():
        raise ValueError("GT IDs must be -1 ignore, 0 background, 1..J")
    if truth.numel() and int(truth.max()) > targets.instance_classes.numel():
        raise ValueError("GT instance ID has no class entry")
    valid = truth >= 0
    truth_valid, predicted_valid = truth[valid], predictions.instance_ids[valid]
    gt_ids = torch.unique(truth_valid[truth_valid > 0])
    pred_ids = torch.unique(predicted_valid[predicted_valid > 0])
    # A sparse ID contingency table avoids allocating point_count * slot_count
    # dense masks for full ScanNet meshes on the CPU.
    gt_compact = torch.zeros_like(truth_valid)
    pred_compact = torch.zeros_like(predicted_valid)
    foreground_gt = truth_valid > 0
    foreground_pred = predicted_valid > 0
    gt_compact[foreground_gt] = torch.searchsorted(gt_ids, truth_valid[foreground_gt]) + 1
    pred_compact[foreground_pred] = torch.searchsorted(pred_ids, predicted_valid[foreground_pred]) + 1
    width = pred_ids.numel() + 1
    counts = torch.bincount(gt_compact * width + pred_compact,
                            minlength=(gt_ids.numel() + 1) * width).reshape(gt_ids.numel() + 1, width)
    intersections = counts[1:, 1:].double()
    gt_sizes, pred_sizes = counts[1:].sum(-1), counts[:, 1:].sum(0)
    union = gt_sizes[:, None] + pred_sizes[None, :] - intersections
    iou = intersections / union.clamp_min(1)
    return truth, valid, gt_ids, pred_ids, gt_sizes, pred_sizes, intersections, iou


def evaluate_predictions(predictions: FrozenPredictions, targets: SceneTargets, *,
                         iou_thresholds: Sequence[float] = (0.25, 0.5),
                         split_merge_fraction: float = 0.2) -> dict:
    """One-to-one IoU and split/merge diagnostics, including unknown classes.

    Only point labels -1 are ignored. Unknown semantic labels (-1 in
    instance_classes) do not remove instances from any geometric denominator.
    Split/merge requires each implicated overlap to cover the stated fraction
    of the GT object; these diagnostics are not benchmark AP definitions.
    """
    if not 0 < split_merge_fraction <= 1:
        raise ValueError("split_merge_fraction must be in (0, 1]")
    if any(not 0 < value <= 1 for value in iou_thresholds):
        raise ValueError("IoU thresholds must be in (0, 1]")
    truth, valid, gt_ids, pred_ids, gt_sizes, pred_sizes, overlap, iou = _evaluation_table(predictions, targets)
    gt_index, pred_index = linear_sum_assignment(-iou)
    matched = {int(g): int(p) for g, p in zip(gt_index, pred_index) if iou[g, p] > 0}
    classes = targets.instance_classes.detach().cpu()
    fractions = overlap / gt_sizes[:, None].clamp_min(1)
    substantial = fractions >= split_merge_fraction
    split = substantial.sum(-1) > 1
    merged = substantial.sum(0) > 1
    rows = []
    values = []
    for g, instance_id in enumerate(gt_ids.tolist()):
        p = matched.get(g)
        score = float(iou[g, p]) if p is not None else 0.0
        values.append(score)
        rows.append(dict(instance_id=instance_id, class_id=int(classes[instance_id - 1]),
                         prediction_id=int(pred_ids[p]) if p is not None else 0,
                         prediction_class_id=int(predictions.class_ids[int(pred_ids[p]) - 1]) if p is not None else -1,
                         iou=score, size=int(gt_sizes[g]), split=bool(split[g]),
                         covered_fraction=float(overlap[g].sum() / gt_sizes[g].clamp_min(1))))
    gt_count, pred_count = gt_ids.numel(), pred_ids.numel()
    thresholds = {}
    for threshold in iou_thresholds:
        # Threshold matching maximizes true-positive count first, total IoU
        # second. Using only the max-sum-IoU pairing can undercount recall.
        eligible = iou >= threshold
        priority = eligible.to(iou) * (min(iou.shape) + 1) + iou
        g, p = linear_sum_assignment(-priority)
        accepted = eligible[g, p]
        true_positive = int(accepted.sum())
        matched_gt_ids = gt_ids[g[accepted]]
        matched_prediction_ids = pred_ids[p[accepted]]
        false_positive_ids = pred_ids[~torch.isin(pred_ids, matched_prediction_ids)]
        thresholds[f"{threshold:g}"] = dict(true_positive=true_positive,
                                              false_negative=gt_count - true_positive,
                                              false_positive=pred_count - true_positive,
                                              recall=true_positive / gt_count if gt_count else None,
                                              precision=true_positive / pred_count if pred_count else None,
                                              matched_gt_instance_ids=matched_gt_ids.tolist(),
                                              matched_prediction_ids=matched_prediction_ids.tolist(),
                                              matched_ious=iou[g[accepted], p[accepted]].tolist(),
                                              false_positive_prediction_ids=false_positive_ids.tolist())
    positive = truth > 0
    foreground = predictions.instance_ids > 0
    correct_foreground = int((positive & foreground).sum())
    unknown_gt = int((classes[gt_ids - 1] < 0).sum())
    unknown_pred = int((predictions.class_ids[pred_ids - 1] < 0).sum())
    active_all = torch.unique(predictions.instance_ids[foreground])
    return dict(protocol="paired_class_agnostic_3d_diagnostics_not_official_ap",
                scene_id=predictions.scene_id, physical_scene_id=predictions.physical_scene_id,
                num_points=truth.numel(), valid_points=int(valid.sum()),
                ignored_points=int((~valid).sum()), gt_instances=gt_count,
                predicted_instances=pred_count, unknown_class_gt_instances=unknown_gt,
                unknown_class_prediction_instances=unknown_pred,
                ignored_only_prediction_instances=active_all.numel() - pred_count,
                mean_matched_iou=sum(values) / gt_count if gt_count else None,
                split_gt_count=int(split.sum()), merged_prediction_count=int(merged.sum()),
                split_merge_fraction=split_merge_fraction, thresholds=thresholds,
                foreground_recall=correct_foreground / int(positive.sum()) if positive.any() else None,
                foreground_precision=correct_foreground / int((foreground & valid).sum()) if (foreground & valid).any() else None,
                merged_prediction_ids=pred_ids[merged].tolist(), instances=rows)


def evaluate_paired_predictions(baseline: FrozenPredictions, updated: FrozenPredictions,
                                targets: SceneTargets, *, iou_threshold: float = 0.5) -> dict:
    """Compare already frozen predictions on exactly the same GT denominator."""
    if baseline.instance_ids.shape != updated.instance_ids.shape:
        raise ValueError("paired predictions must use the same vertex ordering")
    if baseline.scene_id != updated.scene_id or baseline.physical_scene_id != updated.physical_scene_id:
        raise ValueError("paired predictions belong to different scenes")
    before = evaluate_predictions(baseline, targets, iou_thresholds=(iou_threshold,))
    after = evaluate_predictions(updated, targets, iou_thresholds=(iou_threshold,))
    return pair_evaluation_reports(before, after, iou_threshold=iou_threshold)


def pair_evaluation_reports(before: dict, after: dict, *, iou_threshold: float = 0.5) -> dict:
    """Pair cached diagnostics, keeping threshold recall and rescues consistent.

    Mean IoU uses the maximum-sum-IoU assignment. Threshold rescue/loss uses the
    separate maximum-true-positive assignment used by recall, so these counts
    cannot contradict the reported recall change.
    """
    if before["scene_id"] != after["scene_id"] or before["physical_scene_id"] != after["physical_scene_id"]:
        raise ValueError("paired reports belong to different scenes")
    for key in ("num_points", "valid_points", "gt_instances", "unknown_class_gt_instances"):
        if before[key] != after[key]:
            raise ValueError("paired GT denominators changed")
    if len(before["instances"]) != len(after["instances"]):
        raise ValueError("paired GT instance sets differ")
    key = f"{iou_threshold:g}"
    prior = before["thresholds"][key]
    current = after["thresholds"][key]
    prior_matches = dict(zip(prior["matched_gt_instance_ids"], prior["matched_ious"]))
    current_matches = dict(zip(current["matched_gt_instance_ids"], current["matched_ious"]))
    rows = []
    for first, second in zip(before["instances"], after["instances"]):
        if any(first[key] != second[key] for key in ("instance_id", "class_id", "size")):
            raise AssertionError("paired GT denominators changed")
        delta = second["iou"] - first["iou"]
        instance_id = first["instance_id"]
        rows.append(dict(instance_id=instance_id, class_id=first["class_id"],
                         baseline_iou=first["iou"], updated_iou=second["iou"], delta_iou=delta,
                         baseline_threshold_iou=prior_matches.get(instance_id, 0.0),
                         updated_threshold_iou=current_matches.get(instance_id, 0.0),
                         rescued=instance_id not in prior_matches and instance_id in current_matches,
                         lost=instance_id in prior_matches and instance_id not in current_matches))
    return dict(protocol="paired_class_agnostic_3d_diagnostics_not_official_ap",
                baseline=before, updated=after, instances=rows,
                improved=sum(row["delta_iou"] > 1e-8 for row in rows),
                worsened=sum(row["delta_iou"] < -1e-8 for row in rows),
                rescued=sum(row["rescued"] for row in rows),
                lost=sum(row["lost"] for row in rows),
                delta_mean_iou=(after["mean_matched_iou"] - before["mean_matched_iou"]) if rows else None,
                delta_false_positive=after["thresholds"][key]["false_positive"] - before["thresholds"][key]["false_positive"])


def export_scannet200(predictions: FrozenPredictions, output_dir: str | Path, *,
                      label_ids: Sequence[int], scene_id: str | None = None,
                      point_indices: Tensor | np.ndarray | None = None) -> Path:
    """Write ``mask_relative_path official_semantic_id confidence`` per slot.

    ``label_ids[c]`` MUST be supplied from the official ScanNet200 constants or
    dataset TSV, not inferred from contiguous training labels. ``point_indices``
    explicitly maps each official mesh vertex to a prediction-domain point;
    -1 means no represented point and becomes background. Unknown predictions
    are emitted with semantic ID 0 and preserved in the sidecar; the official
    evaluator handles unsupported labels, while our geometric diagnostics keep
    unknown-class instances. This function does not read ground truth.
    """
    mapping = [int(value) for value in label_ids]
    if not mapping or any(value <= 0 for value in mapping) or len(set(mapping)) != len(mapping):
        raise ValueError("provide distinct positive official semantic IDs in model vocabulary order")
    known = predictions.class_ids >= 0
    if known.any() and int(predictions.class_ids[known].max()) >= len(mapping):
        raise ValueError("official label mapping does not cover prediction classes")
    name = predictions.scene_id if scene_id is None else scene_id
    if not name or Path(name).name != name or any(char in name for char in ("/", "\\", "..")):
        raise ValueError("scene_id must be a simple scene name")
    ids = predictions.instance_ids
    if point_indices is not None:
        index = torch.as_tensor(point_indices, dtype=torch.long, device="cpu")
        if index.ndim != 1 or (index < -1).any() or (index.numel() and int(index.max()) >= ids.numel()):
            raise ValueError("invalid official-vertex to prediction-point mapping")
        mapped = torch.zeros(index.numel(), dtype=torch.long)
        represented = index >= 0
        mapped[represented] = ids[index[represented]]
        ids = mapped
    destination = Path(output_dir)
    mask_dir = destination / "predicted_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    lines, instances = [], []
    for instance_id in torch.unique(ids[ids > 0]).tolist():
        slot = instance_id - 1
        category = int(predictions.class_ids[slot])
        official_id = mapping[category] if category >= 0 else 0
        relative = Path("predicted_masks") / f"{name}_{instance_id:04d}.txt"
        np.savetxt(destination / relative, (ids == instance_id).numpy().astype(np.uint8), fmt="%d")
        score = float(predictions.scores[slot])
        lines.append(f"{relative.as_posix()} {official_id} {score:.9g}\n")
        instances.append(dict(instance_id=instance_id, class_id=category,
                              official_semantic_id=official_id, score=score,
                              mask=relative.as_posix(), num_vertices=int((ids == instance_id).sum())))
    output = destination / f"{name}.txt"
    output.write_text("".join(lines), encoding="utf-8")
    sidecar = dict(format="scannet_instance_prediction_text",
                   evaluation="run_the_official_scannet200_evaluator_separately",
                   scene_id=name, physical_scene_id=predictions.physical_scene_id,
                   num_vertices=ids.numel(), label_ids=mapping,
                   unknown_prediction_policy="preserve_masks_and_emit_semantic_id_0",
                   instances=instances)
    (destination / f"{name}.predictions.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return output
