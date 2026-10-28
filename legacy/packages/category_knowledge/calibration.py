"""Prepare reviewed training observations as 2D-projected weak owner labels.

This reads the already frozen scene0191/0119 observations and official filtered
2D labels. It does not run SAM, fit a model, read evaluation-scene annotations,
or claim that dominant-pixel attribution is Gaussian/mesh ground truth.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

TRAIN_SCENES = ("scene0191_00", "scene0119_00")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def projected_owner_labels(contributor_ids, maximum, opacity, actual, known, instance_ids,
                           target_instance, gaussian_count, *, occlusion_unknown=None):
    """Unanimous known dominant pixels give a weak label; everything else is -1.

    A Gaussian without a dominant pixel, with any unknown dominant pixel, or
    whose dominant pixels cross the target boundary remains unknown. Other
    known instances count as external; unlabelled pixels never do.
    """
    arrays = [np.asarray(x) for x in (contributor_ids, maximum, opacity, actual, known, instance_ids)]
    ids, maximum, opacity, actual, known, instance_ids = arrays
    if ids.ndim != 2 or any(x.shape != ids.shape for x in arrays):
        raise ValueError("contributions, observation and official labels must share image coordinates")
    if ids.dtype.kind not in "iu" or instance_ids.dtype.kind not in "iu" or gaussian_count < 1 or target_instance <= 0:
        raise ValueError("integer Gaussian/instance IDs and a positive target instance are required")
    if not np.isfinite(maximum).all() or not np.isfinite(opacity).all() or np.any(maximum < 0) or np.any(opacity < 0):
        raise ValueError("render contributions must be finite/nonnegative")
    valid = (ids >= 0) & (maximum > 0) & (opacity > 0) & actual.astype(bool)
    if np.any(ids[valid] >= gaussian_count):
        raise ValueError("contributor ID exceeds the frozen Gaussian domain")
    known = known.astype(bool) & (instance_ids > 0)
    if occlusion_unknown is not None:
        occlusion_unknown = np.asarray(occlusion_unknown, bool)
        if occlusion_unknown.shape != ids.shape:
            raise ValueError("occlusion mask coordinates differ")
        known &= ~occlusion_unknown
    observed = np.bincount(ids[valid], minlength=gaussian_count)
    labelled = np.bincount(ids[valid & known], minlength=gaussian_count)
    foreground = np.bincount(ids[valid & known & (instance_ids == target_instance)], minlength=gaussian_count)
    unanimous = (observed > 0) & (labelled == observed)
    owner = np.full(gaussian_count, -1, np.int64)
    owner[unanimous & (foreground == labelled)] = 0
    owner[unanimous & (foreground == 0)] = 1
    return owner, {"dominant_pixels": observed, "known_dominant_pixels": labelled}


def _accepted_sources(source_root, review_path):
    root = Path(source_root)
    fixed = _read(root / "评价/固定目标对应.json")
    review = _read(review_path)
    if review.get("observation_fingerprint") != fixed.get("observation_fingerprint"):
        raise ValueError("manual review and fixed identities refer to different observations")
    exclusions = {}
    for item in review["exclusions"]:
        key = (item["scene_id"], item["uid"], str(item["camera_uid"]))
        if key[0] not in TRAIN_SCENES or key in exclusions or not item.get("reason") or not item.get("evidence"):
            raise ValueError("manual exclusions require unique training identities and image evidence")
        exclusions[key] = item
    identities = {(x["scene_id"], x["uid"]): x for x in fixed["objects"] if x["scene_id"] in TRAIN_SCENES}
    records = _read(root / "拟合/观察计数.json")["records"]
    scenes = {sid: _read(root / "场景" / sid / "目标.json") for sid in TRAIN_SCENES}
    grouped, seen = defaultdict(list), set()
    for record in records:
        sid, uid, camera = record["scene_id"], record["uid"], str(record["camera_uid"])
        key = sid, uid, camera
        if sid not in TRAIN_SCENES or key in seen or key in exclusions:
            raise ValueError("accepted records contain evaluation, duplicate or excluded observations")
        seen.add(key)
        identity = identities.get((sid, uid))
        if not identity or identity.get("status") != "matched" or record["object_id"] != identity["object_id"]:
            raise ValueError("accepted observation differs from its frozen official identity")
        obj = next((x for x in scenes[sid]["objects"] if x["uid"] == uid), None)
        views = [x for x in (obj or {}).get("views", []) if str(x["camera_uid"]) == camera]
        if len(views) != 1 or views[0]["role"] != "construction":
            raise ValueError("calibration must use an accepted construction camera, never heldout")
        grouped[identity["object_id"], camera].append((record, identity, obj, views[0]))
    selected, duplicates = [], []
    for (uid, camera), sources in sorted(grouped.items()):
        # Multiple partial prompts for the same physical object/camera are not
        # independent observations. Select by immutable source UID, not labels,
        # quality, IoU or a preferred method's outcome.
        sources.sort(key=lambda x: x[0]["uid"])
        selected.append(sources[0])
        if len(sources) > 1:
            duplicates.append({"physical_object_uid": uid, "camera_uid": camera,
                               "selected_source_uid": sources[0][0]["uid"],
                               "other_accepted_sources": [x[0]["uid"] for x in sources[1:]]})
    return selected, scenes, {"observation_fingerprint": fixed["observation_fingerprint"],
                              "review_path": str(Path(review_path)), "accepted_source_observations": len(records),
                              "unique_physical_cameras": len(selected), "physical_objects": len({x[0] for x in grouped}),
                              "duplicate_camera_policy": "first accepted source UID in lexical order, independent of GT/quality",
                              "duplicate_sources": duplicates, "manual_exclusion_count": len(exclusions)}


def calibration_records(source_root, *, review_path=None, annotation_root=None, max_rows=8192,
                        seed=0, annotation_loader=None):
    """Return small manifest/array records in memory; source inputs remain read-only."""
    root = Path(source_root)
    if review_path is None:
        review_path = Path(__file__).resolve().parents[2] / "experiments/observation_correction/training_review.json"
    if max_rows is not None and (not isinstance(max_rows, int) or max_rows < 1):
        raise ValueError("max_rows must be a positive integer or None")
    if annotation_loader is None:
        from experiments.observation_correction.data import load_annotation
        annotation_loader = load_annotation
    selected, scenes, summary = _accepted_sources(root, review_path)
    rng = np.random.default_rng(seed)
    output, skipped = [], []
    for record, identity, obj, view in selected:
        sid, uid, frame = record["scene_id"], record["uid"], Path(view["image_name"]).stem
        scene = root / "场景" / sid
        folder = scene / "观察" / uid / frame
        observation_path = folder / "observation.json"
        observation = _read(observation_path)
        if observation.get("status") not in {"complete", "completed", "ok", "success"} or str(observation["camera_uid"]) != str(view["camera_uid"]):
            raise ValueError("accepted observation is incomplete or its camera changed")
        prediction_path, mass_path = folder / "prediction.npz", folder / "mass.npz"
        contribution_path = scene / "贡献" / (frame + ".npz")
        with np.load(prediction_path, allow_pickle=False) as arrays:
            sam, actual = np.asarray(arrays["sam"], bool), np.asarray(arrays["actual_observed_pixels"], bool)
            occlusion = (np.asarray(arrays["occlusion_unknown_pixels"], bool) if "occlusion_unknown_pixels" in arrays
                         else np.asarray(arrays["unknown_pixels"], bool) if "unknown_pixels" in arrays else None)
        with np.load(contribution_path, allow_pickle=False) as arrays:
            ids, maximum, opacity = (np.asarray(arrays[key]) for key in ("ids", "maximum", "opacity"))
        if occlusion is None:
            if "unknown_ids" not in observation:
                raise ValueError("accepted observation has no declared occlusion-unknown domain")
            occlusion = np.isin(ids, observation["unknown_ids"])
        kwargs = {"host": True}
        if annotation_root is not None:
            kwargs["annotation_root"] = annotation_root
        annotation = annotation_loader(sid, view["image_name"], (sam.shape[1], sam.shape[0]), **kwargs)
        known = np.asarray(annotation["known"], bool)
        instance = np.asarray(annotation["instance_ids"])
        if any(x.shape != sam.shape for x in (actual, known, instance, occlusion)):
            raise ValueError("saved prediction and official annotation coordinates differ")
        domain = actual & known & ~occlusion
        target = instance == identity["instance_id"]
        counts = {"tp": int((sam & target & domain).sum()), "fn": int((~sam & target & domain).sum()),
                  "fp": int((sam & ~target & domain).sum()), "tn": int((~sam & ~target & domain).sum())}
        if any(int(record[key]) != value for key, value in counts.items()):
            raise ValueError("official known-pixel counts differ from the frozen accepted record")
        count = int(scenes[sid]["gaussian_count"])
        labels, pixel_counts = projected_owner_labels(ids, maximum, opacity, actual, known, instance,
                                                      int(identity["instance_id"]), count, occlusion_unknown=occlusion)
        with np.load(mass_path, allow_pickle=False) as arrays:
            positive, visible = (np.asarray(arrays[key], np.float64) for key in ("positive", "visible"))
        if (positive.shape != (count,) or visible.shape != (count,) or not np.isfinite(positive).all()
                or not np.isfinite(visible).all() or np.any(positive < 0) or np.any(visible < 0)
                or np.any(positive > visible + 2e-5 * np.maximum(visible, np.finfo(np.float32).tiny))):
            raise ValueError("saved rendering masses differ from the frozen Gaussian domain")
        baseline_path = scene / "结果/可见性汇总" / (uid + ".npz")
        with np.load(baseline_path, allow_pickle=False) as arrays:
            baseline = np.asarray(arrays["local_selected"])
        if baseline.ndim != 1 or baseline.dtype.kind not in "iu" or np.any(baseline < 0) or np.any(baseline >= count):
            raise ValueError("G2 baseline IDs must address the frozen Gaussian rows")
        index = np.flatnonzero(visible > 0)
        known_index = index[labels[index] >= 0]
        if not len(known_index):
            skipped.append({"scene_id": sid, "source_uid": uid, "camera_uid": view["camera_uid"],
                            "reason": "no_unanimous_known_dominant_pixel_label"})
            continue
        if max_rows is not None and len(index) > max_rows:
            index = np.sort(rng.choice(index, max_rows, replace=False))
            if not np.any(labels[index] >= 0):
                index[0] = int(rng.choice(known_index))
                index.sort()
        observations = np.zeros((len(index), 8), np.float32)
        # Separate float32 renderer accumulations can exceed visible by a few
        # parts per million. Reject larger disagreement; clamp only this roundoff.
        observations[:, 0] = np.clip(positive[index] / visible[index], 0, 1)
        observations[:, 2] = np.log1p(visible[index])
        observations[:, 3] = np.isin(index, baseline)
        observations[:, 5] = np.log(2.)  # Exactly one physical construction camera.
        observations[:, 6] = 1  # Target mask observed even when it excludes this row.
        # No independent external prompt existed. Mask exterior stays zero
        # external evidence, despite known-other labels used for calibration.
        annotation_source = (f"official_filtered_mesh_projection:{sid}:{annotation.get('instance_member', frame)}"
                             f";semantic={annotation.get('semantic_member', frame)};instance={identity['instance_id']}"
                             f";boundary_pixels={annotation.get('boundary_pixels', 2)};fixed={root / '评价/固定目标对应.json'}")
        filename = f"{sid}--{uid}--{frame}.npz"
        entry = {"scene_id": sid, "physical_object_uid": identity["object_id"], "target_uid": uid,
                 "camera_uid": str(view["camera_uid"]), "npz": "samples/" + filename,
                 "annotation_source": annotation_source, "point_domain": "gaussian_rows_with_2d_projected_weak_owner",
                 "source_observation": str(observation_path), "prediction": str(prediction_path),
                 "render_mass": str(mass_path), "dominant_mapping": str(contribution_path),
                 "g2_baseline": str(baseline_path), "known_pixel_counts": counts,
                 "visible_gaussian_rows": int(np.sum(visible > 0)), "sampled_rows": len(index),
                 "target_rows": int(np.sum(labels[index] == 0)), "external_rows": int(np.sum(labels[index] == 1)),
                 "unknown_rows": int(np.sum(labels[index] < 0)), "part_supervision": False,
                 "render_fraction_roundoff_clipped_rows": int(np.sum(positive[index] > visible[index])),
                 "weak_label_rule": "all actual dominant pixels known and unanimous target/other; mixed/missing/occluded=-1"}
        arrays = {"observations": observations, "known_owner": labels[index], "known": labels[index] >= 0,
                  "gaussian_ids": index, "dominant_pixel_count": pixel_counts["dominant_pixels"][index],
                  "known_dominant_pixel_count": pixel_counts["known_dominant_pixels"][index]}
        output.append((entry, arrays))
    manifest = {"schema_version": 1, "supervision": "owner_only_2d_projection_weak_labels",
                "training_scenes": list(TRAIN_SCENES), "source_root": str(root), **summary,
                "external_observation_policy": "zero: SAM exterior is not independent external evidence",
                "labels_are_3d_ground_truth": False, "reads_evaluation_annotations": False,
                "samples": [entry for entry, _ in output], "skipped": skipped}
    return manifest, output


def prepare_calibration(source_root, destination, **kwargs):
    """Write only new calibration NPZ/manifest files under destination."""
    destination = Path(destination)
    if destination.resolve() == Path(source_root).resolve():
        raise ValueError("calibration destination must differ from the frozen observation root")
    manifest, records = calibration_records(source_root, **kwargs)
    destination.mkdir(parents=True, exist_ok=True)
    for entry, arrays in records:
        path = destination / entry["npz"]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
    path = destination / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path
