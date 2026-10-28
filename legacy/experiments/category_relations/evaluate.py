"""CPU evaluation of the complete, frozen two-scene category-relation run.

No annotation is opened until ``predictions_complete`` is true and all fourteen
scene exports have been loaded. The old 38-object domain and full 103-object
domain are evaluated separately. This module never changes a prediction.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np


ARMS = ("B0", "legacy_B_initial", "A", "B", "C", "D", "E")
SCENES = ("scene0025_01", "scene0645_00")
PAIRS = tuple(dict.fromkeys([
    ("legacy_B_initial", "A"), ("A", "B"), ("B", "C"), ("C", "D"),
    ("E", "D"), ("B", "D"),
    *[("B0", arm) for arm in ARMS if arm != "B0"],
    *[("legacy_B_initial", arm) for arm in ("B", "C", "D", "E")],
]))
PURPOSES = {
    "A_vs_legacy_B_initial": "common_pipeline_changes_including_generic_visual_review",
    "B_vs_A": "2d_model_stack_replacement_not_pure_weight_effect",
    "C_vs_B": "category_directed_observation_strategy",
    "D_vs_C": "explicit_category_relation_card_given_shared_observations",
    "D_vs_E": "relation_binding_negative_control",
    "D_vs_B": "complete_observation_and_relation_effect",
}
LOCAL_AP_THRESHOLDS = tuple(round(.50 + .05 * index, 2) for index in range(10))
LOCAL_AP_PROTOCOL = dict(
    name="local_confidence_ranked_precision_envelope_ap_not_official",
    registration="written_before_prepare_domains_first_annotation_read",
    domains=["legacy38", "full103"],
    geometry_iou_threshold=.50, semantic_iou_thresholds=list(LOCAL_AP_THRESHOLDS),
    point_domain="existing_joint_instance_evaluation_table; only GT point label -1 ignored",
    geometry_gt="all positive GT instances present on valid vertices, including unknown classes; no new size or visibility filter",
    predictions="all nonempty predictions on valid vertices; empty/ignore-only predictions retained in per_prediction but not ranked",
    confidence="original exported numeric score, fixed per stable UID across A-E",
    ordering="descending confidence, ascending stable UID, scene ID, prediction slot ID",
    matching="greedy in confidence order; same-scene unmatched GT with largest IoU >= threshold; lowest GT instance ID breaks IoU ties",
    integration="category_priors.evaluator.average_precision continuous recall precision envelope",
    semantic="same-class matches; macro over known GT classes present in the reported scope; unknown predictions never semantic TP; unknown GT still retained in geometry",
    aggregation="per scene; equal-scene macro over defined AP values; pooled confidence ranking across both scenes with no cross-scene matches",
    prediction_pairing="exact stable UID only; missing sides have null IoU/delta; fallback numeric IDs are arm-local, never identity matches",
    negative_changes="every raw delta < 0 retained without epsilon; threshold losses and new false positives retained separately",
)


def freeze_local_ap_protocol(output):
    path = Path(output) / "local-ap-protocol.json"
    if path.exists():
        if read_json(path) != LOCAL_AP_PROTOCOL:
            raise ValueError("Local AP protocol changed after registration")
    else:
        write_json(path, LOCAL_AP_PROTOCOL)


def local_ap_table(prediction, targets, identities, table=None):
    """Reuse the established valid-vertex IoU table without changing its GT set."""
    from category_priors.joint_instance.evaluation import _evaluation_table
    if table is None:
        table = _evaluation_table(prediction, targets)
    _, _, gt_ids, pred_ids, _, _, _, iou = table
    gt_ids, pred_ids = gt_ids.numpy(), pred_ids.numpy()
    by_slot = {row["slot_id"]: row for row in identities}
    return dict(scene_id=prediction.scene_id, gt_ids=gt_ids, pred_ids=pred_ids,
        gt_classes=targets.instance_classes.numpy()[gt_ids - 1],
        pred_classes=prediction.class_ids.numpy()[pred_ids - 1], iou=iou.numpy(),
        scores=np.asarray([by_slot[int(pid)]["score"] for pid in pred_ids], dtype=np.float64),
        uids=[by_slot[int(pid)]["uid"] for pid in pred_ids])


def confidence_ranked_ap(tables, threshold, class_id=None, *, assignments=False):
    """Local AP: confidence-greedy matching, never a global-IoU assignment."""
    from category_priors.evaluator import average_precision
    candidates, eligible_gt, matched = [], [], set()
    for scene_index, table in enumerate(tables):
        eligible_gt.append(np.ones(len(table["gt_ids"]), bool) if class_id is None
                           else table["gt_classes"] == class_id)
        for column, pid in enumerate(table["pred_ids"]):
            if class_id is not None and int(table["pred_classes"][column]) != class_id:
                continue
            score = float(table["scores"][column])
            if not np.isfinite(score):
                raise ValueError("AP confidence must be finite")
            candidates.append((score, str(table["uids"][column]), table["scene_id"], int(pid), scene_index, column))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2], row[3]))
    gt_count = sum(int(mask.sum()) for mask in eligible_gt)
    true_positives, rows = [], []
    for rank, (score, uid, sid, pid, scene_index, column) in enumerate(candidates, 1):
        table = tables[scene_index]
        possible = [int(index) for index in np.flatnonzero(
            eligible_gt[scene_index] & (table["iou"][:, column] >= threshold))
            if (scene_index, int(index)) not in matched]
        selected = min(possible, key=lambda index: (-float(table["iou"][index, column]),
                                                   int(table["gt_ids"][index]))) if possible else None
        accepted = selected is not None
        true_positives.append(int(accepted))
        if accepted:
            matched.add((scene_index, selected))
        if assignments:
            rows.append(dict(scene_id=sid, uid=uid, prediction_id=pid, score=score, rank=rank,
                true_positive=accepted, false_positive=not accepted,
                matched_gt_id=int(table["gt_ids"][selected]) if accepted else None,
                matched_iou=float(table["iou"][selected, column]) if accepted else None))
    cumulative = np.cumsum(np.asarray(true_positives, dtype=np.float64))
    precision = cumulative / np.arange(1, len(cumulative) + 1)
    recall = cumulative / gt_count if gt_count else np.zeros(len(cumulative))
    tp = int(cumulative[-1]) if len(cumulative) else 0
    result = dict(ap=average_precision(recall, precision) if gt_count else None,
        gt_instances=gt_count, predictions=len(candidates), true_positive=tp,
        false_positive=len(candidates) - tp, false_negative=gt_count - tp)
    if assignments:
        result["assignments"] = rows
    return result


def local_ap_metrics(tables):
    geometry = confidence_ranked_ap(tables, .50, assignments=True)
    known_classes = sorted({int(value) for table in tables for value in table["gt_classes"] if value >= 0})
    per_class = []
    for class_id in known_classes:
        thresholds = {f"{value:.2f}": confidence_ranked_ap(tables, value, class_id)
                      for value in LOCAL_AP_THRESHOLDS}
        per_class.append(dict(class_id=class_id, gt_instances=thresholds["0.50"]["gt_instances"],
            predictions=thresholds["0.50"]["predictions"], ap50=thresholds["0.50"]["ap"],
            map_50_95=float(np.mean([value["ap"] for value in thresholds.values()])), thresholds=thresholds))
    return dict(protocol=LOCAL_AP_PROTOCOL["name"], local_geometry_ap50=geometry["ap"],
        local_semantic_map_50_95=float(np.mean([row["map_50_95"] for row in per_class])) if per_class else None,
        local_semantic_ap50=float(np.mean([row["ap50"] for row in per_class])) if per_class else None,
        gt_instances=geometry["gt_instances"], semantic_gt_classes=len(known_classes),
        unknown_gt_instances=sum(int(np.count_nonzero(table["gt_classes"] < 0)) for table in tables),
        unknown_prediction_instances=sum(int(np.count_nonzero(table["pred_classes"] < 0)) for table in tables),
        geometry=geometry, semantic_per_class=per_class)


def ap_metric_columns(report):
    return {key: report[key] for key in
            ("local_geometry_ap50", "local_semantic_map_50_95", "local_semantic_ap50")}


def scene_macro_ap(scene_reports):
    result = dict(protocol=LOCAL_AP_PROTOCOL["name"], scene_count=len(scene_reports))
    for key in ("local_geometry_ap50", "local_semantic_map_50_95", "local_semantic_ap50"):
        values = [report[key] for report in scene_reports.values() if report[key] is not None]
        result[key] = float(np.mean(values)) if values else None
        result[key + "_defined_scenes"] = len(values)
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def resolve(base, value):
    path = Path(value)
    return path if path.is_absolute() else Path(base) / path


def instance_uid(scene_id, identifier, metadata):
    return str(metadata.get("uid") or metadata.get("object_uid") or metadata.get("source_uid") or metadata.get("candidate_uid")
               or f"{scene_id}:instance:{identifier}")


def load_scene_export(path, scene_id):
    """Convert existing -1-background JSON into the established CPU format."""
    import torch
    from category_priors.joint_instance.data import physical_id, taxonomy
    from category_priors.joint_instance.evaluation import FrozenPredictions
    from experiments.joint_instance.import_baseline import CLASS_NAMES

    path = Path(path)
    raw = read_json(path)
    if raw.get("scene_id", scene_id) != scene_id:
        raise ValueError(f"Wrong scene_id in {path}")
    if "point_labels" in raw:
        labels = np.asarray(raw["point_labels"])
    else:
        labels = np.load(resolve(path.parent, raw["point_labels_path"]), allow_pickle=False)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or (labels < -1).any():
        raise ValueError(f"point_labels must be a 1D integer array with -1 background: {path}")
    labels = labels.astype(np.int64, copy=False)
    declared = {int(key): item for key, item in raw["instances"].items() if int(key) >= 0}
    orphan = set(np.unique(labels[labels >= 0]).tolist()) - set(declared)
    if orphan:
        raise ValueError(f"Undeclared point labels in {path}: {sorted(orphan)}")
    vocab = taxonomy()["class_names"]
    lookup = {name: index for index, name in enumerate(vocab)}
    ids = np.zeros(len(labels), dtype=np.int64)
    classes, scores, records = [], [], []
    seen_uids = set()
    for slot, identifier in enumerate(sorted(declared), 1):
        item = declared[identifier]
        name = str(item.get("class", "unknown")).strip().lower()
        mapped_name = CLASS_NAMES.get(name, name)
        class_id = lookup.get(mapped_name, -1)
        score = float(item["score"])
        uid = instance_uid(scene_id, identifier, item)
        if uid in seen_uids:
            raise ValueError(f"Duplicate stable UID in {path}: {uid}")
        seen_uids.add(uid)
        ids[labels == identifier] = slot
        classes.append(class_id)
        scores.append(score)
        records.append(dict(slot_id=slot, export_id=identifier, uid=uid,
            source_class=name, class_id=class_id, score=score,
            gaussian_count=int(np.count_nonzero(labels == identifier)),
            uid_fallback=not any(item.get(k) for k in ("uid", "object_uid", "source_uid", "candidate_uid"))))
    frozen = FrozenPredictions(torch.from_numpy(ids), torch.tensor(classes, dtype=torch.long),
                               torch.tensor(scores, dtype=torch.float32), scene_id, physical_id(scene_id))
    return frozen, records


def load_completed_grid(manifest_path):
    """Prediction-only barrier. Do not add target reads to this function."""
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    if manifest.get("predictions_complete") is not True:
        raise RuntimeError("All predictions must finish before evaluation/rendering: predictions_complete is not true")
    if tuple(manifest.get("arms", ARMS)) != ARMS or manifest.get("c0_count") != 374:
        raise ValueError("Expected the seven declared arms and fixed 374-C0 cohort")
    specs = {row["scene_id"]: row for row in manifest["scenes"]}
    if len(manifest["scenes"]) != 2 or set(specs) != set(SCENES):
        raise ValueError("Only the two existing scenes are authorized")
    paths = {arm: {sid: manifest_path.parent / "scenes" / arm / sid / "scene.json" for sid in SCENES}
             for arm in ARMS}
    missing = [str(path) for scenes in paths.values() for path in scenes.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete prediction grid: " + ", ".join(missing))
    grid, identities = {}, {}
    for arm in ARMS:
        grid[arm], identities[arm] = {}, {}
        for sid in SCENES:
            grid[arm][sid], identities[arm][sid] = load_scene_export(paths[arm][sid], sid)
    for sid in SCENES:
        if len({grid[arm][sid].instance_ids.numel() for arm in ARMS}) != 1:
            raise ValueError(f"Gaussian count/order domain changed between arms: {sid}")
        known = {}
        for arm in ("A", "B", "C", "D", "E"):
            for row in identities[arm][sid]:
                frozen_class = (row["source_class"], row["score"])
                if row["uid"] in known and known[row["uid"]] != frozen_class:
                    raise ValueError(f"Class/AP confidence changed across new arms for UID {row['uid']}")
                known[row["uid"]] = frozen_class
    return manifest, specs, grid, identities, paths


def map_prediction(prediction, mapping):
    import torch
    from category_priors.joint_instance.evaluation import FrozenPredictions
    mapping = np.asarray(mapping)
    if mapping.ndim != 1 or mapping.dtype.kind not in "iu" or (mapping < -1).any():
        raise ValueError("Expected a 1D integer mesh-to-Gaussian mapping")
    if mapping.size and mapping.max() >= prediction.instance_ids.numel():
        raise ValueError("Mapping exceeds the fixed Gaussian ordering")
    labels = torch.zeros(len(mapping), dtype=torch.long)
    visible = mapping >= 0
    labels[torch.from_numpy(visible)] = prediction.instance_ids[torch.from_numpy(mapping[visible].astype(np.int64))]
    return FrozenPredictions(labels, prediction.class_ids, prediction.scores,
                             prediction.scene_id, prediction.physical_scene_id)


def prepare_domains(manifest_path, specs, grid, output):
    """First GT reads: invoked only after load_completed_grid has returned."""
    import torch
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, apply_transform, map_gaussians_to_gt
    from category_priors.recheck_evaluation import ground_truth_objects
    from category_priors.taxonomy import load_taxonomy
    from category_priors.joint_instance.data import load_targets, taxonomy
    from category_priors.joint_instance.types import SceneTargets
    from experiments.joint_instance.import_baseline import CLASS_NAMES

    base = Path(manifest_path).resolve().parent
    vocab = taxonomy()["class_names"]
    domains = {"legacy38": {}, "full103": {}}
    for sid in SCENES:
        spec = specs[sid]
        legacy = spec["legacy"]
        gt_xyz, gt = load_ground_truth_npz(resolve(base, legacy["gt_npz"]), sid)
        gaussian_xyz = apply_transform(load_ply_xyz(resolve(base, spec["gaussian_ply"])),
                                       legacy["gaussian_to_gt_transform"])
        if len(gaussian_xyz) != grid["B0"][sid].instance_ids.numel():
            raise ValueError(f"Gaussian PLY differs from prediction domain: {sid}")
        mapping, diagnostics = map_gaussians_to_gt(gt_xyz, gaussian_xyz, np.arange(len(gaussian_xyz)), .05)
        objects = ground_truth_objects(gt, gt_xyz, load_taxonomy().canonical_classes, 100)
        ids = np.zeros(len(gt_xyz), dtype=np.int64)
        classes, identity_rows = [], []
        for index, obj in enumerate(objects, 1):
            ids[obj.mask] = index
            name = CLASS_NAMES.get(obj.class_name, obj.class_name)
            classes.append(vocab.index(name) if name in vocab else -1)
            identity_rows.append(dict(instance_id=index, original_gt_id=obj.gt_id, original_class=obj.class_name))
        target = output / "inputs" / f"{sid}-legacy38-target.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, instance_ids=ids, instance_classes=np.asarray(classes, dtype=np.int64))
        map_path = target.with_name(f"{sid}-legacy38-mapping.npy")
        np.save(map_path, mapping)
        domains["legacy38"][sid] = dict(targets=SceneTargets(torch.from_numpy(ids), torch.tensor(classes, dtype=torch.long)),
            mapping=mapping, target_path=str(target), mapping_path=str(map_path), gt_identities=identity_rows,
            mapping_diagnostics=diagnostics)
        full = spec["full"]
        full_target = resolve(base, full["mesh_target"])
        full_mapping = resolve(base, full["mesh_mapping"])
        domains["full103"][sid] = dict(targets=load_targets(full_target),
            mapping=np.load(full_mapping, allow_pickle=False), target_path=str(full_target), mapping_path=str(full_mapping),
            official_gt=str(resolve(base, full["official_gt"])), gt_identities=[])
    for name, expected in (("legacy38", 38), ("full103", 103)):
        actual = sum(int(np.unique(row["targets"].instance_ids.numpy()[row["targets"].instance_ids.numpy() > 0]).size)
                     for row in domains[name].values())
        if actual != expected:
            raise ValueError(f"{name}: GT denominator is {actual}, expected {expected}; do not silently relabel the scope")
    return domains


def prediction_rows(prediction, targets, report, identities, table=None, ap_assignments=()):
    """All declared predictions, including unknown/empty/unrepresented slots."""
    from category_priors.joint_instance.evaluation import _evaluation_table
    if table is None:
        table = _evaluation_table(prediction, targets)
    _, _, gt_ids, pred_ids, _, pred_sizes, _, iou = table
    lookup = {int(pid): index for index, pid in enumerate(pred_ids)}
    threshold = report["thresholds"]["0.5"]
    tp = set(threshold["matched_prediction_ids"])
    assigned = {row["prediction_id"]: row["instance_id"] for row in report["instances"] if row["prediction_id"]}
    ap_by_slot = {row["prediction_id"]: row for row in ap_assignments}
    rows = []
    for identity in identities:
        pid = identity["slot_id"]
        index = lookup.get(pid)
        best = int(iou[:, index].argmax()) if index is not None and len(gt_ids) else None
        rows.append(dict(**identity, target_vertices=int(pred_sizes[index]) if index is not None else 0,
            best_gt_id=int(gt_ids[best]) if best is not None else None,
            best_iou=float(iou[best, index]) if best is not None else 0.,
            assigned_gt_id=assigned.get(pid), true_positive_50=pid in tp,
            false_positive_50=index is not None and pid not in tp,
            local_ap50_true_positive=ap_by_slot[pid]["true_positive"] if pid in ap_by_slot else None,
            local_ap50_false_positive=ap_by_slot[pid]["false_positive"] if pid in ap_by_slot else None,
            local_ap50_rank=ap_by_slot.get(pid, {}).get("rank"),
            merged=pid in report["merged_prediction_ids"],
            status="active" if index is not None else "no_valid_target_vertices"))
    return rows


def paired_prediction_rows(before_rows, after_rows, *, domain, scene_id, baseline, updated):
    """Exact UID pairs; legacy numeric fallback IDs never establish identity."""
    def indexed(rows, arm):
        return {(row["uid"], arm if row.get("uid_fallback") else None): row for row in rows}
    before, after = indexed(before_rows, baseline), indexed(after_rows, updated)
    result = []
    for key in sorted(set(before) | set(after), key=lambda value: (value[0], value[1] or "")):
        first, second = before.get(key), after.get(key)
        both = first is not None and second is not None
        item = dict(domain=domain, comparison=f"{updated}_vs_{baseline}", baseline=baseline, updated=updated,
            scene_id=scene_id, uid=key[0], uid_is_stable=key[1] is None,
            identity_scope="stable_uid" if key[1] is None else "arm_local_fallback",
            baseline_present=first is not None, updated_present=second is not None,
            presence="both" if both else "missing_baseline" if first is None else "missing_updated",
            delta_best_iou=second["best_iou"] - first["best_iou"] if both else None,
            same_best_gt=first["best_gt_id"] == second["best_gt_id"] if both else None,
            false_positive_protocol="existing_maximum_TP_IoU50_matching; local_ap50_fields_use_confidence_greedy")
        for prefix, row in (("baseline", first), ("updated", second)):
            item[prefix + "_status"] = row["status"] if row is not None else "missing"
            for field in ("best_iou", "best_gt_id", "false_positive_50", "true_positive_50",
                          "local_ap50_false_positive", "local_ap50_true_positive", "class_id", "score",
                          "export_id", "gaussian_count", "target_vertices"):
                item[prefix + "_" + field] = row.get(field) if row is not None else None
        item["new_false_positive"] = bool(second["false_positive_50"] and not first["false_positive_50"]) if both else None
        item["removed_false_positive"] = bool(first["false_positive_50"] and not second["false_positive_50"]) if both else None
        item["lost_true_positive_50"] = bool(first["true_positive_50"] and not second["true_positive_50"]) if both else None
        item["new_local_ap50_false_positive"] = bool(second.get("local_ap50_false_positive") and
            not first.get("local_ap50_false_positive")) if both else None
        item["lost_local_ap50_true_positive"] = bool(first.get("local_ap50_true_positive") and
            not second.get("local_ap50_true_positive")) if both else None
        item["unpaired_updated_false_positive"] = bool(first is None and second is not None and second["false_positive_50"])
        item["degradation_reasons"] = ";".join(reason for reason, applies in (
            ("negative_best_iou_delta", item["delta_best_iou"] is not None and item["delta_best_iou"] < 0),
            ("missing_updated_uid", key[1] is None and first is not None and second is None),
            ("unpaired_updated_false_positive", key[1] is None and item["unpaired_updated_false_positive"]),
            ("lost_true_positive_50", item["lost_true_positive_50"]),
            ("new_false_positive_50", item["new_false_positive"]),
            ("lost_local_ap50_true_positive", item["lost_local_ap50_true_positive"]),
            ("new_local_ap50_false_positive", item["new_local_ap50_false_positive"])) if applies)
        result.append(item)
    return result


def _summary(scene_reports):
    reports = list(scene_reports.values())
    return dict(scene_count=len(reports), gt_instances=sum(r["gt_instances"] for r in reports),
        mean_iou=float(np.mean([r["mean_matched_iou"] for r in reports])),
        pooled_object_mean_iou=sum(sum(g["iou"] for g in r["instances"]) for r in reports) / sum(r["gt_instances"] for r in reports),
        recall_50=float(np.mean([r["thresholds"]["0.5"]["recall"] for r in reports])),
        false_positive_50=sum(r["thresholds"]["0.5"]["false_positive"] for r in reports),
        split_gt=sum(r["split_gt_count"] for r in reports), merged_predictions=sum(r["merged_prediction_count"] for r in reports))


def evaluate(manifest_path, output_dir=None):
    import torch
    from category_priors.joint_instance.data import taxonomy
    from category_priors.joint_instance.evaluation import evaluate_predictions, pair_evaluation_reports, export_scannet200, _evaluation_table
    from category_priors.joint_instance.comparison import _false_positive_changes
    from category_priors.joint_instance.official_evaluation import run_official

    manifest_path = Path(manifest_path).resolve()
    manifest, specs, grid, identities, paths = load_completed_grid(manifest_path)
    output = Path(output_dir).resolve() if output_dir else manifest_path.parent / "evaluation"
    if (output / "evaluation.json").exists():
        raise FileExistsError("Completed evaluation already exists; do not overwrite scientific results")
    output.mkdir(parents=True, exist_ok=True)
    freeze_local_ap_protocol(output)
    domains = prepare_domains(manifest_path, specs, grid, output)
    result = dict(complete=False, manifest=str(manifest_path), arms=list(ARMS), scenes=list(SCENES), c0_count=374,
        scope="two_previously_examined_scenes_descriptive_paired_comparison_not_independent_generalization",
        class_policy="frozen_automatic_class_and_score_across_A_to_E_unknown_geometry_retained",
        geometry_protocol="existing_joint_instance_maximum_sum_IoU_one_to_one_and_maximum_TP_threshold_matching",
        prediction_identities=identities, local_ap_protocol=LOCAL_AP_PROTOCOL, domains={}, official_ap={})
    gt_rows, pred_rows, paired_rows, paired_pred_rows, fp_rows, metrics = [], [], [], [], [], []
    for domain_name, scene_domains in domains.items():
        domain = dict(conditions={arm: {"scenes": {}} for arm in ARMS}, comparisons={}, inputs={})
        mapped = {arm: {} for arm in ARMS}
        ap_tables = {arm: {} for arm in ARMS}
        prediction_records = {arm: {} for arm in ARMS}
        for sid, source in scene_domains.items():
            domain["inputs"][sid] = {key: source[key] for key in ("target_path", "mapping_path", "gt_identities")}
            original_ids = {r["instance_id"]: r for r in source["gt_identities"]}
            for arm in ARMS:
                pred = map_prediction(grid[arm][sid], source["mapping"])
                mapped[arm][sid] = pred
                report = evaluate_predictions(pred, source["targets"])
                domain["conditions"][arm]["scenes"][sid] = report
                table = _evaluation_table(pred, source["targets"])
                ap_tables[arm][sid] = local_ap_table(pred, source["targets"], identities[arm][sid], table)
                local_ap = local_ap_metrics([ap_tables[arm][sid]])
                domain["conditions"][arm].setdefault("local_ap", {"scenes": {}})["scenes"][sid] = local_ap
                identity_by_slot = {r["slot_id"]: r for r in identities[arm][sid]}
                for row in report["instances"]:
                    gt_rows.append(dict(domain=domain_name, arm=arm, scene_id=sid, **row,
                        original_gt_id=original_ids.get(row["instance_id"], {}).get("original_gt_id"),
                        prediction_uid=identity_by_slot.get(row["prediction_id"], {}).get("uid")))
                prediction_records[arm][sid] = prediction_rows(pred, source["targets"], report,
                    identities[arm][sid], table, local_ap["geometry"]["assignments"])
                pred_rows.extend(dict(domain=domain_name, arm=arm, scene_id=sid, **row)
                    for row in prediction_records[arm][sid])
        for arm in ARMS:
            summary = _summary(domain["conditions"][arm]["scenes"])
            local = domain["conditions"][arm]["local_ap"]
            local["scene_macro"] = scene_macro_ap(local["scenes"])
            local["pooled"] = local_ap_metrics(list(ap_tables[arm].values()))
            summary.update(ap_metric_columns(local["scene_macro"]))
            domain["conditions"][arm]["summary"] = summary
            metrics.append(dict(domain=domain_name, arm=arm, scene_id="scene_macro", **summary))
            pooled = local["pooled"]
            reports = list(domain["conditions"][arm]["scenes"].values())
            metrics.append(dict(domain=domain_name, arm=arm, scene_id="pooled", scene_count=len(reports),
                gt_instances=pooled["gt_instances"], mean_iou=summary["pooled_object_mean_iou"],
                recall_50=sum(report["thresholds"]["0.5"]["true_positive"] for report in reports) / pooled["gt_instances"],
                false_positive_50=summary["false_positive_50"], split_gt=summary["split_gt"],
                merged_predictions=summary["merged_predictions"], **ap_metric_columns(pooled)))
            for sid, report in domain["conditions"][arm]["scenes"].items():
                metrics.append(dict(domain=domain_name, arm=arm, scene_id=sid, gt_instances=report["gt_instances"],
                    mean_iou=report["mean_matched_iou"], recall_50=report["thresholds"]["0.5"]["recall"],
                    false_positive_50=report["thresholds"]["0.5"]["false_positive"],
                    split_gt=report["split_gt_count"], merged_predictions=report["merged_prediction_count"],
                    **ap_metric_columns(local["scenes"][sid])))
        for before, after in PAIRS:
            key = f"{after}_vs_{before}"
            pair = dict(baseline=before, updated=after, purpose=PURPOSES.get(key, "versus_frozen_anchor"), scenes={})
            for sid, source in scene_domains.items():
                first, second = (domain["conditions"][arm]["scenes"][sid] for arm in (before, after))
                change = pair_evaluation_reports(first, second)
                change.pop("baseline"); change.pop("updated")
                change["improved"] = sum(row["delta_iou"] > 0 for row in change["instances"])
                change["worsened"] = sum(row["delta_iou"] < 0 for row in change["instances"])
                change.update(_false_positive_changes(mapped[before][sid], mapped[after][sid],
                    source["targets"].instance_ids >= 0, first["thresholds"]["0.5"], second["thresholds"]["0.5"]))
                pair["scenes"][sid] = change
                before_gt = {row["instance_id"]: row for row in first["instances"]}
                after_gt = {row["instance_id"]: row for row in second["instances"]}
                for row in change["instances"]:
                    item = dict(domain=domain_name, comparison=key, baseline=before, updated=after, scene_id=sid, **row,
                        baseline_prediction_id=before_gt[row["instance_id"]]["prediction_id"],
                        updated_prediction_id=after_gt[row["instance_id"]]["prediction_id"])
                    paired_rows.append(item)
                paired_pred_rows.extend(paired_prediction_rows(prediction_records[before][sid],
                    prediction_records[after][sid], domain=domain_name, scene_id=sid,
                    baseline=before, updated=after))
                for state, field, arm in (("new", "new_false_positive_ids", after), ("removed", "removed_false_positive_ids", before)):
                    lookup = {r["slot_id"]: r for r in identities[arm][sid]}
                    for pid in change[field]:
                        fp_rows.append(dict(domain=domain_name, comparison=key, scene_id=sid, state=state, arm=arm,
                                            prediction_id=pid, **lookup[pid]))
            pair["summary"] = dict(delta_mean_iou=float(np.mean([r["delta_mean_iou"] for r in pair["scenes"].values()])),
                **{field: sum(r[field] for r in pair["scenes"].values()) for field in
                   ("improved", "worsened", "rescued", "lost", "new_false_positive_count", "removed_false_positive_count", "delta_false_positive")})
            domain["comparisons"][key] = pair
        result["domains"][domain_name] = domain
    evaluator = resolve(manifest_path.parent, manifest["evaluator_path"]) if manifest.get("evaluator_path") else None
    official = dict(protocol="scannet200_protocol_adapter", official_server_result=False,
        scope="full103_domain_198_known_object_classes_excluding_wall_floor_unknown_classes_not_AP_targets", conditions={})
    if evaluator is None or not evaluator.is_file():
        official.update(status="unavailable", reason="No existing evaluator_path supplied; AP is not invented and no download is attempted")
    else:
        gt_dir = output / "official" / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        for sid, source in domains["full103"].items():
            shutil.copyfile(source["official_gt"], gt_dir / f"{sid}.txt")
            for arm in ARMS:
                export_scannet200(grid[arm][sid], output / "official" / arm, label_ids=taxonomy()["label_ids"], point_indices=source["mapping"])
        for arm in ARMS:
            try:
                ap = run_official(output / "official" / arm, gt_dir, evaluator, output / "official" / f"{arm}.json")
                official["conditions"][arm] = dict(status="complete", metrics=ap["metrics"], path=str(output / "official" / f"{arm}.json"))
            except Exception as error:
                official["conditions"][arm] = dict(status="failed", metrics=None, error=f"{type(error).__name__}: {error}")
        official["status"] = "complete" if all(r["status"] == "complete" for r in official["conditions"].values()) else "incomplete"
    result["official_ap"] = official
    ap_rows = []
    for arm, entry in official["conditions"].items():
        values = entry.get("metrics") or {}
        ap_rows.append(dict(arm=arm, status=entry["status"],
            AP=values.get("all_ap"), AP50=values.get("all_ap_50%"), AP25=values.get("all_ap_25%")))
    write_csv(output / "official_ap.csv", ap_rows)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "per_gt.csv", gt_rows)
    write_csv(output / "per_prediction.csv", pred_rows)
    write_csv(output / "paired_gt.csv", paired_rows)
    write_csv(output / "all_degradations.csv", [row for row in paired_rows if row["delta_iou"] < 0 or row["lost"]])
    write_csv(output / "paired_prediction.csv", paired_pred_rows)
    write_csv(output / "perprediction_degradations.csv", [row for row in paired_pred_rows if row["degradation_reasons"]])
    write_csv(output / "false_positive_changes.csv", fp_rows)
    result.update(complete=True, files={name: str(output / name) for name in
        ("metrics.csv", "official_ap.csv", "per_gt.csv", "per_prediction.csv", "paired_gt.csv", "all_degradations.csv",
         "paired_prediction.csv", "perprediction_degradations.csv", "false_positive_changes.csv", "local-ap-protocol.json")})
    write_json(output / "evaluation.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    result = evaluate(args.manifest, args.output_dir)
    print(json.dumps({"complete": result["complete"], "official_ap": result["official_ap"]["status"],
        "domains": {name: {arm: data["summary"] for arm, data in value["conditions"].items()}
                    for name, value in result["domains"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
