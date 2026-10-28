"""Fit on two training scenes; score fixed identities after observations freeze."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np

from category_priors.category_relations import apply_scene_deltas, membership_delta
from category_priors.effective_repair_core import g2_members
from category_priors.observation_correction import ObservationCorrectionModel, fuse_corrected_observations
from experiments.observation_correction.common import (
    ARCHIVE, HOST, METHODS, OUTPUT, SCENES, TRAIN_SCENES, local_path, read, snapshot_npz, write,
)
from experiments.observation_correction.data import load_annotation, target_regions
from experiments.observation_correction.visuals import (
    observation_panel, photo_comparison, pointcloud_viewer, write_gallery,
)

PHOTO_PAIRS = ((METHODS[0], METHODS[1]), (METHODS[1], METHODS[2]), (METHODS[0], METHODS[2]))
CHANGE_COUNTS = ("added_true", "added_false", "lost_true", "removed_false")


def _path(value, directory):
    path = local_path(value)
    return path if path.is_absolute() else Path(directory) / path


def _members(path, count):
    with np.load(path, allow_pickle=False) as arrays:
        values = arrays["members"]
    if values.dtype == np.bool_:
        if values.shape != (count,):
            raise ValueError("Boolean members disagree with Gaussian count")
        values = np.flatnonzero(values)
    if values.ndim != 1 or values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= count):
        raise ValueError("Invalid Gaussian member indices")
    return np.unique(values.astype(np.int64))


def _mask(indices, count):
    result = np.zeros(count, bool)
    result[np.asarray(indices, np.int64)] = True
    return result


def _freeze_inputs(root):
    """Read no labels until every prepared construction observation is terminal."""
    scenes, observations, fingerprint = {}, {}, hashlib.sha256()
    for sid in SCENES:
        directory = root / "场景" / sid
        manifest_path = directory / "目标.json"
        manifest = read(manifest_path)
        if manifest["scene_id"] != sid:
            raise ValueError("Scene identity differs from its directory")
        if not manifest["objects"]:
            raise ValueError(f"Planned scene has no fixed targets; finish view selection first: {sid}")
        scenes[sid] = manifest
        fingerprint.update(manifest_path.read_bytes())
        seen_uids = set()
        for obj in manifest["objects"]:
            uid = obj["uid"]
            if uid in seen_uids:
                raise ValueError("Duplicate object UID")
            seen_uids.add(uid)
            views = [view for view in obj["views"] if view["role"] == "construction"]
            if len(views) != 2:
                raise ValueError(f"Two frozen construction views required: {sid}/{uid}")
            if len({str(view["camera_uid"]) for view in views}) != len(views):
                raise ValueError("One observation per physical camera is required")
            heldout = {str(view["camera_uid"]) for view in obj["views"] if view["role"] == "heldout"}
            if heldout & {str(view["camera_uid"]) for view in views}:
                raise ValueError("A held-out camera was used for construction")
            for view in views:
                folder = directory / "观察" / uid / Path(view["image_name"]).stem
                path = folder / "observation.json"
                observation = read(path)
                if observation.get("status") in (None, "pending", "running", "in_progress"):
                    raise ValueError(f"Observation is not fixed: {path}")
                if str(observation["camera_uid"]) != str(view["camera_uid"]):
                    raise ValueError("Observation/camera identity mismatch")
                fingerprint.update(path.read_bytes())
                files = [folder / "prediction.npz", folder / "mass.npz"]
                succeeded = observation.get("status") in ("complete", "completed", "ok", "success")
                observation["_usable"] = succeeded and all(path.is_file() for path in files)
                if succeeded and not observation["_usable"]:
                    raise FileNotFoundError(f"Completed observation lacks arrays: {folder}")
                for artifact in files:
                    if artifact.is_file():
                        with artifact.open("rb") as stream:
                            for block in iter(lambda: stream.read(1024 * 1024), b""):
                                fingerprint.update(block)
                observation["_folder"] = folder
                observations[(sid, uid, str(view["camera_uid"]))] = observation
    return scenes, observations, fingerprint.hexdigest()


def _annotation(sid, view):
    from PIL import Image
    with Image.open(local_path(view["rgb"])) as image:
        size = image.size
    return load_annotation(sid, view["image_name"], size)


def _identities(root, scenes, fingerprint):
    """The prepared seed point chooses the whole official instance exactly once."""
    identities = {}
    for sid, manifest in scenes.items():
        for obj in manifest["objects"]:
            identity = dict(scene_id=sid, uid=obj["uid"], status="unknown", instance_id=None,
                            object_id=None, reason=None, seed_view=obj["seed_view"],
                            seed_point=obj["seed_point"])
            seed = next((view for view in obj["views"]
                         if Path(view["image_name"]).stem == Path(obj["seed_view"]).stem), None)
            if seed is None:
                identity["reason"] = "seed_view_not_in_frozen_panel"
            else:
                annotation = _annotation(sid, seed)
                x, y = map(float, obj["seed_point"])
                height, width = annotation["known"].shape
                if not np.isfinite([x, y]).all() or not (0 <= x < width and 0 <= y < height):
                    identity["reason"] = "seed_outside_image"
                else:
                    x, y = int(np.floor(x + .5)), int(np.floor(y + .5))
                    x, y = min(x, width - 1), min(y, height - 1)
                    instance = int(annotation["instance_ids"][y, x])
                    if instance <= 0 or not annotation["known"][y, x]:
                        identity["reason"] = "seed_unlabelled_or_uncertain_boundary"
                    else:
                        identity.update(status="matched", instance_id=instance,
                                        object_id=f"{sid}:official_instance:{instance}")
            identities[(sid, obj["uid"])] = identity
    payload = dict(observation_fingerprint=fingerprint,
                   identity_rule="prepared_seed_point_official_instance_interior_whole_object",
                   objects=list(identities.values()))
    path = root / "评价" / "固定目标对应.json"
    if path.is_file() and read(path) != payload:
        raise ValueError("Frozen GT correspondence or observation inputs changed; use a separate output directory")
    write(path, payload)
    return identities


def _training_records(root, scenes, observations, identities):
    review = read(Path(__file__).with_name("training_review.json"))
    exclusions = {}
    for entry in review["exclusions"]:
        key = (entry["scene_id"], entry["uid"], str(entry["camera_uid"]))
        if key[0] not in TRAIN_SCENES or key not in observations or key in exclusions:
            raise ValueError("Training review refers to an invalid or duplicate observation")
        if not entry.get("reason") or not entry.get("evidence"):
            raise ValueError("Training exclusion needs an identity reason and image evidence")
        exclusions[key] = entry
    frozen = read(root / "评价" / "固定目标对应.json")["observation_fingerprint"]
    if review["observation_fingerprint"] != frozen:
        raise ValueError("Training annotation review belongs to different fixed observations")
    write(root / "拟合" / "标注复核.json", review)
    records, skipped = [], []
    for sid in TRAIN_SCENES:
        for obj in scenes[sid]["objects"]:
            identity = identities[(sid, obj["uid"])]
            for view in obj["views"]:
                if view["role"] != "construction":
                    continue
                observation = observations[(sid, obj["uid"], str(view["camera_uid"]))]
                row = dict(scene_id=sid, uid=obj["uid"], camera_uid=str(view["camera_uid"]))
                exclusion = exclusions.get((sid, obj["uid"], str(view["camera_uid"])))
                if exclusion is not None:
                    skipped.append(dict(row, reason=exclusion["reason"],
                                        evidence=exclusion["evidence"]))
                    continue
                if identity["status"] != "matched" or not observation["_usable"]:
                    skipped.append(dict(row, reason=identity.get("reason") or observation["status"]))
                    continue
                with np.load(observation["_folder"] / "prediction.npz", allow_pickle=False) as arrays:
                    sam = np.asarray(arrays["sam"], bool)
                    actual = np.asarray(arrays["actual_observed_pixels"], bool)
                    annotation = _annotation(sid, view)
                    if sam.shape != annotation["known"].shape or actual.shape != sam.shape:
                        raise ValueError("Observation and annotation coordinates differ")
                    domain = actual & annotation["known"]
                    if "occlusion_unknown_pixels" in arrays:
                        domain &= ~np.asarray(arrays["occlusion_unknown_pixels"], bool)
                        occlusion_source = "saved_occlusion_unknown_pixels"
                    elif "unknown_pixels" in arrays:
                        domain &= ~np.asarray(arrays["unknown_pixels"], bool)
                        occlusion_source = "saved_unknown_pixels"
                    elif "unknown_ids" in observation:
                        with np.load(root / "场景" / sid / "贡献" / (Path(view["image_name"]).stem + ".npz"),
                                     allow_pickle=False) as contribution:
                            domain &= ~np.isin(contribution["ids"], observation["unknown_ids"])
                        occlusion_source = "saved_unknown_gaussian_ids"
                    else:
                        raise ValueError("Training observations must declare their occlusion-unknown pixels or IDs")
                regions = target_regions(annotation, identity["instance_id"])
                foreground, background = regions["foreground"] & domain, regions["background"] & domain
                counts = dict(tp=int((sam & foreground).sum()), fn=int((~sam & foreground).sum()),
                              fp=int((sam & background).sum()), tn=int((~sam & background).sum()))
                if not any(counts.values()):
                    skipped.append(dict(row, reason="no_known_observed_pixels"))
                    continue
                records.append(dict(row, object_id=identity["object_id"], category=obj.get("category"),
                                    features=observation["features"], occlusion_source=occlusion_source, **counts))
    write(root / "拟合" / "观察计数.json", dict(records=records, skipped=skipped))
    return records


def _calibration_diagnostic(model, rows):
    """Equal physical-object weight; these are likelihood diagnostics, not IoU."""
    result = {}
    for head, positive, negative in (("t", "tp", "fn"), ("f", "fp", "tn")):
        grouped = defaultdict(list)
        for row in rows:
            n = row[positive] + row[negative]
            if not n:
                continue
            p = np.clip(model.predict(row["features"], row.get("category"))[head], 1e-6, 1 - 1e-6)
            q = row[positive] / n
            grouped[row["object_id"]].append({
                "log_loss": float(-q * np.log(p) - (1 - q) * np.log(1 - p)),
                "brier": float(q * (1 - p) ** 2 + (1 - q) * p ** 2),
                "observed_rate": q, "predicted_rate": float(p),
            })
        result[head] = {"objects": len(grouped)}
        for key in ("log_loss", "brier", "observed_rate", "predicted_rate"):
            result[head][key] = (float(np.mean([np.mean([r[key] for r in values])
                                               for values in grouped.values()])) if grouped else None)
    return result


def _fit(root, records):
    if {row["scene_id"] for row in records} != set(TRAIN_SCENES):
        raise ValueError("Both training scenes need eligible fixed observations")
    folds = []
    for heldout in TRAIN_SCENES:
        train = [row for row in records if row["scene_id"] != heldout]
        test = [row for row in records if row["scene_id"] == heldout]
        row = dict(training_scenes=sorted({r["scene_id"] for r in train}), heldout_scene=heldout)
        for name, category in (("generic", False), ("category", True)):
            row[name] = _calibration_diagnostic(ObservationCorrectionModel(include_category=category).fit(train), test)
        folds.append(row)
    models = {name: ObservationCorrectionModel(include_category=category).fit(records)
              for name, category in ((METHODS[1], False), (METHODS[2], True))}
    for name, model in models.items():
        model.save(root / "拟合" / (name + ".joblib"))
    write(root / "拟合" / "诊断.json", dict(
        training_scenes=list(TRAIN_SCENES), cross_scene=folds,
        logistic_C=1.0, feature_scaling="training_only_object_balanced",
        weighting="one_weight_per_physical_object_per_truth_head_equal_observations",
        category_effect="category_intercepts_only_unseen_or_missing_uses_generic",
        models={name: dict(categories=list(model.categories_),
                           weights=model.training_weight_summary_)
                for name, model in models.items()}))
    return models


def fit_category_shuffle(root=OUTPUT, *, seed=0):
    """Optional diagnostic, never run automatically or overwrite the three arms.

    Move a physical object's complete category vector as one block. Equal-size
    strata preserve the category counts and within-object source disagreement.
    Singleton strata cannot be shuffled and are reported explicitly.
    """
    root = Path(root)
    records = read(root / "拟合" / "观察计数.json")["records"]
    if {row["scene_id"] for row in records} != set(TRAIN_SCENES):
        raise ValueError("Shuffle may only use the same two training scenes")
    groups = defaultdict(list)
    for index, row in enumerate(records):
        groups[row["object_id"]].append(index)
    groups = {key: sorted(indices, key=lambda i: (records[i]["uid"], records[i]["camera_uid"]))
              for key, indices in groups.items()}
    strata = defaultdict(list)
    for key, indices in groups.items():
        strata[len(indices)].append(key)
    rng = np.random.default_rng(seed)
    shuffled = [dict(row) for row in records]
    assignments = []
    for size, object_ids in sorted(strata.items()):
        objects = sorted(object_ids)
        if len(objects) > 1:
            order = list(rng.permutation(objects))
            donors = dict(zip(order, np.roll(order, int(rng.integers(1, len(order))))))
        else:
            donors = {objects[0]: objects[0]}
        for recipient in objects:
            donor = str(donors[recipient])
            for target, source in zip(groups[recipient], groups[donor]):
                shuffled[target]["category"] = records[source].get("category")
            assignments.append(dict(object_id=recipient, category_donor=donor,
                                    observation_count=size, changed_object=recipient != donor))
    before = Counter(row.get("category") for row in records)
    after = Counter(row.get("category") for row in shuffled)
    if before != after:
        raise AssertionError("Block shuffle changed category frequencies")
    model = ObservationCorrectionModel(include_category=True).fit(shuffled)
    original = ObservationCorrectionModel.load(root / "拟合" / (METHODS[2] + ".joblib"))
    if model.categories_ != original.categories_:
        raise AssertionError("Block shuffle changed the category vocabulary")
    folder = root / "拟合" / "类别打乱"
    model.save(folder / f"seed-{seed}.joblib")
    write(folder / f"seed-{seed}.json", dict(
        seed=seed, unit="physical_object_category_vector_block",
        strata="equal_eligible_observation_count", assignments=assignments,
        category_vocabulary=list(model.categories_), logistic_C=1.0,
        changed_observation_categories=sum(a.get("category") != b.get("category")
                                           for a, b in zip(records, shuffled)),
        unshufflable_physical_objects=sum(not row["changed_object"] for row in assignments),
        preserves_within_object_source_category_disagreement=True,
        preserves_global_category_counts_and_parameter_count=True,
        original_three_conditions_unchanged=True))
    return model


def _baseline(manifest, directory):
    for key in ("baseline_file", "source_prediction", "baseline"):
        value = manifest.get(key)
        if value:
            baseline = read(_path(value, directory)) if isinstance(value, str) else value
            break
    else:
        candidate = directory / "来源场景.json"
        if not candidate.is_file():
            raise ValueError("Prepared scene must supply its common original baseline")
        baseline = read(candidate)
    if len(baseline["point_labels"]) != manifest["gaussian_count"]:
        raise ValueError("Baseline Gaussian ordering/count mismatch")
    return baseline


def _local_results(obj, count, old, observations, sid, models):
    masses = []
    for view in obj["views"]:
        if view["role"] != "construction":
            continue
        observation = observations[(sid, obj["uid"], str(view["camera_uid"]))]
        if not observation["_usable"]:
            continue
        with np.load(observation["_folder"] / "mass.npz", allow_pickle=False) as arrays:
            positive, negative = [np.asarray(arrays[key], np.float64) for key in ("positive", "negative")]
        if positive.shape != (count,) or negative.shape != (count,):
            raise ValueError("Measured masses disagree with Gaussian count")
        masses.append(dict(camera_uid=str(view["camera_uid"]), positive_mass=positive,
                           negative_mass=negative, features=observation["features"]))
    positive = np.stack([row["positive_mass"] for row in masses]) if masses else np.zeros((0, count))
    negative = np.stack([row["negative_mass"] for row in masses]) if masses else np.zeros((0, count))
    support = g2_members(positive, positive + negative)
    exclusion = g2_members(negative, positive + negative)
    target, external = support["members"], exclusion["members"]
    local = membership_delta(old, target, external)
    results = {METHODS[0]: dict(local_selected=local, confirmed_target=target, confirmed_external=external,
                               unknown=~(_mask(np.setxor1d(target, external), count)),
                               score=support["inside"] - exclusion["inside"], rates=[])}
    for name, model in models.items():
        calibrated, rates = [], []
        for row in masses:
            rate = model.predict(row["features"], obj.get("category"))
            calibrated.append(dict(row, t=rate["t"], f=rate["f"]))
            rates.append(dict(camera_uid=row["camera_uid"], **rate,
                              abstained=bool(rate["t"] <= rate["f"])))
        fused = fuse_corrected_observations(calibrated, _mask(old, count))
        target, external = np.flatnonzero(fused.confirmed_target), np.flatnonzero(fused.negative)
        local = membership_delta(old, target, external)
        if not np.array_equal(local, np.flatnonzero(fused.members)):
            raise AssertionError("Correction fusion and membership delta disagree")
        results[name] = dict(local_selected=local, confirmed_target=target, confirmed_external=external,
                             unknown=fused.unknown, score=fused.score, rates=rates)
    return results


def _assemble(root, scenes, observations, models):
    results, scene_reports = {}, []
    for sid, manifest in scenes.items():
        directory, count = root / "场景" / sid, manifest["gaussian_count"]
        baseline = _baseline(manifest, directory)
        baseline_uids = {value.get("object_uid", f"{sid}:B0:{int(key):06d}"): int(key)
                         for key, value in baseline["instances"].items()}
        baseline_labels = np.asarray(baseline["point_labels"], np.int64)
        for obj in manifest["objects"]:
            old = _members(_path(obj["members_file"], directory), count)
            owner_uid = obj.get("source_uid", obj["uid"])
            baseline_old = (np.flatnonzero(baseline_labels == baseline_uids[owner_uid])
                            if owner_uid in baseline_uids else np.empty(0, np.int64))
            if np.setdiff1d(baseline_old, old).size:
                raise ValueError(f"Common baseline ownership must be contained in the source: {sid}/{obj['uid']}")
            result = _local_results(obj, count, old, observations, sid, models)
            results[(sid, obj["uid"])] = result
        for name in METHODS:
            proposals = []
            for obj in manifest["objects"]:
                row = results[(sid, obj["uid"])][name]
                proposals.append(dict(uid=obj.get("source_uid", obj["uid"]),
                                      confirmed_target=row["confirmed_target"],
                                      confirmed_external=row["confirmed_external"]))
            assembled = apply_scene_deltas(baseline, proposals, scene_id=sid)
            labels = np.asarray(assembled["payload"]["point_labels"], np.int64)
            instances = assembled["payload"]["instances"]
            export = {value["object_uid"]: int(key) for key, value in instances.items()}
            destination = directory / "结果" / name
            snapshot_npz(destination / "scene.npz", point_labels=labels)
            write(destination / "scene.json", dict(instances=instances, point_labels_file="scene.npz",
                                                  summary=assembled["summary"]))
            for obj in manifest["objects"]:
                row = results[(sid, obj["uid"])][name]
                owner_uid = obj.get("source_uid", obj["uid"])
                written = np.flatnonzero(labels == export[owner_uid]) if owner_uid in export else np.empty(0, np.int64)
                raw_id = baseline_uids.get(owner_uid)
                old = (np.flatnonzero(baseline_labels == raw_id)
                       if raw_id is not None else np.empty(0, np.int64))
                other_owner = (baseline_labels >= 0)
                if raw_id is not None:
                    other_owner &= baseline_labels != raw_id
                local = row["local_selected"]
                row["written_members"] = written
                row["writeback"] = dict(
                    local_selected_count=len(local), written_count=len(written),
                    baseline_owned_count=len(old),
                    lost_to_scene_count=len(np.setdiff1d(local, written)),
                    retained_by_scene_count=len(np.setdiff1d(written, local)),
                    claimed_other_source_count=int(np.count_nonzero(other_owner[local])),
                    taken_from_other_source_count=int(np.count_nonzero(other_owner[written])),
                    removed_original_count=len(np.setdiff1d(old, written)),
                    **assembled["objects"][owner_uid])
                snapshot_npz(destination / (obj["uid"] + ".npz"), local_selected=local,
                             written_members=written, confirmed_target=row["confirmed_target"],
                             confirmed_external=row["confirmed_external"], unknown=row["unknown"], score=row["score"])
                write(destination / (obj["uid"] + ".json"),
                      dict(uid=obj["uid"], source_uid=owner_uid, rates=row["rates"], writeback=row["writeback"]))
                for key in ("unknown", "score", "confirmed_target", "confirmed_external"):
                    del row[key]
            scene_reports.append(dict(scene_id=sid, method=name, **assembled["summary"]))
    return results, scene_reports


def _binary_score(predicted, truth, known):
    predicted, truth, known = map(lambda a: np.asarray(a, bool), (predicted, truth, known))
    if predicted.shape != truth.shape or truth.shape != known.shape:
        raise ValueError("Prediction/GT/domain coordinates differ")
    tp = int((predicted & truth & known).sum())
    fp = int((predicted & ~truth & known).sum())
    fn = int((~predicted & truth & known).sum())
    denominator = tp + fp + fn
    gt_count = int((truth & known).sum())
    # A target absent from this image has no object IoU for *any* method;
    # keep its false-positive counts without changing the compared cohort.
    return dict(iou=tp / denominator if gt_count else None, tp=tp, fp=fp, fn=fn,
                known_pixels=int(known.sum()), gt_pixels=gt_count, gt_visible=bool(gt_count),
                predicted_pixels=int((predicted & known).sum()))


def _mesh_domain(manifest, directory, xyz):
    """Existing geometry-only mesh mapping; never used to fit or choose a target."""
    spec = manifest.get("evaluation_3d") or manifest.get("full") or {}
    sid = manifest["scene_id"]
    if not spec:
        prefix = HOST / "validation/joint-instance/targets" / sid
        spec = dict(mesh_mapping=str(prefix) + "-mapping.npy", mesh_target=str(prefix) + "-mesh.npz",
                    input=str(HOST / "validation/joint-instance/inputs-native" / (sid + ".npz")),
                    aggregation=str(ARCHIVE / "data/scannet-minimal/scans" / sid / (sid + ".aggregation.json")),
                    segments=str(ARCHIVE / "data/scannet-minimal/scans" / sid / (sid + "_vh_clean_2.0.010000.segs.json")))
    required = ("mesh_mapping", "mesh_target")
    if any(key not in spec or not _path(spec[key], directory).is_file() for key in required):
        return None, "existing_mesh_mapping_unavailable"
    if spec.get("gaussian_xyz_sha256"):
        digest = hashlib.sha256(np.ascontiguousarray(xyz, dtype=np.float32).tobytes()).hexdigest()
        if digest != spec["gaussian_xyz_sha256"]:
            return None, "mesh_mapping_gaussian_order_incompatible"
    elif spec.get("input") and _path(spec["input"], directory).is_file():
        with np.load(_path(spec["input"], directory), allow_pickle=False) as arrays:
            if "xyz" not in arrays or not np.array_equal(arrays["xyz"], xyz):
                return None, "mesh_mapping_gaussian_order_incompatible"
    else:
        return None, "mesh_mapping_gaussian_order_unverified"
    mapping = np.load(_path(spec["mesh_mapping"], directory), allow_pickle=False)
    with np.load(_path(spec["mesh_target"], directory), allow_pickle=False) as arrays:
        target = np.asarray(arrays["instance_ids"])
    if (mapping.ndim != 1 or target.shape != mapping.shape or mapping.dtype.kind not in "iu"
            or np.any(mapping < -1) or np.any(mapping >= manifest["gaussian_count"])):
        return None, "existing_mesh_mapping_incompatible"
    explicit = spec.get("official_instance_to_mesh_instance")
    if explicit is not None:
        correspondence = {int(key): int(value) for key, value in explicit.items()}
    else:
        aggregation = spec.get("aggregation") or str(
            ARCHIVE / "data/scannet-minimal/scans" / sid / (sid + ".aggregation.json"))
        segments = spec.get("segments") or str(
            ARCHIVE / "data/scannet-minimal/scans" / sid / (sid + "_vh_clean_2.0.010000.segs.json"))
        if not _path(aggregation, directory).is_file() or not _path(segments, directory).is_file():
            return None, "official_instance_mesh_identity_unavailable"
        groups = read(_path(aggregation, directory))["segGroups"]
        segmentation = np.asarray(read(_path(segments, directory))["segIndices"])
        if segmentation.shape != target.shape:
            return None, "mesh_vertex_order_or_count_incompatible"
        correspondence = {}
        for group in groups:
            selected = np.isin(segmentation, group["segments"])
            values = np.unique(target[selected])
            # ScanNet/AnnotationTools/Filter2dAnnotations/Filter2dAnnotations.cpp
            # stores objectId + 1 (idxToObjectIds). Verify a
            # one-to-one full group in this prepared mesh domain, never best IoU.
            if (len(values) == 1 and values[0] not in spec.get("unknown_instance_ids", [-1])
                    and np.array_equal(selected, target == values[0])):
                correspondence[int(group["objectId"]) + 1] = int(values[0])
    known = ~np.isin(target, spec.get("unknown_instance_ids", [-1]))
    return dict(mapping=mapping, target=target, known=known, correspondence=correspondence), None


def _construction_panels(root, sid, obj, gaussian_count):
    """Render already-saved observations; never infer masks or read GT."""
    from PIL import Image

    directory = root / "场景" / sid
    rows = []
    for view in obj["views"]:
        if view["role"] != "construction":
            continue
        frame = Path(view["image_name"]).stem
        folder = directory / "观察" / obj["uid"] / frame
        observation = (read(folder / "observation.json") if (folder / "observation.json").is_file()
                       else {"status": "observation_missing"})
        arrays = {}
        if (folder / "prediction.npz").is_file():
            with np.load(folder / "prediction.npz", allow_pickle=False) as saved:
                for key in ("source", "sam", "coverage_foreground", "actual_observed_pixels"):
                    if key in saved:
                        arrays[key] = np.asarray(saved[key], bool)
        elif observation.get("status") in ("complete", "completed", "ok", "success"):
            observation = dict(observation, status="prediction_missing")
        # Even a missing point/mask keeps the available source projection visible.
        source = None
        contribution_path = directory / "贡献" / (frame + ".npz")
        if "source" not in arrays and contribution_path.is_file():
            members = _members(_path(obj["members_file"], directory), gaussian_count)
            with np.load(contribution_path, allow_pickle=False) as contribution:
                source = ((contribution["ids"] >= 0) & (contribution["maximum"] > 0)
                          & (contribution["opacity"] > 0) & np.isin(contribution["ids"], members))
        with Image.open(local_path(view["rgb"])) as image:
            rgb = np.asarray(image.convert("RGB"))
        destination = root / "看图" / sid / obj["uid"] / ("构建-" + frame) / "观察.png"
        path = observation_panel(destination, rgb, observation, arrays, source=source,
                                 title=f"场景 {sid} / {obj['uid']} / 构建照片 {frame}")
        rows.append(dict(scene_id=sid, uid=obj["uid"], image_name=view["image_name"],
                         camera_uid=str(view["camera_uid"]), status=observation.get("status"),
                         path=path, link_label=f"构建 {frame}：观察",
                         counts={key: int(mask.sum()) for key, mask in arrays.items()},
                         actual_input=observation.get("actual_input"), features=observation.get("features")))
    return rows


def preview_observations(scene_id, root=OUTPUT):
    """CPU preview for one prepared scene, without fitting or opening GT."""
    root = Path(root)
    manifest = read(root / "场景" / scene_id / "目标.json")
    rows, entries = [], []
    for obj in manifest["objects"]:
        panels = _construction_panels(root, scene_id, obj, manifest["gaussian_count"])
        rows.extend(panels)
        entries.append(dict(scene_id=scene_id, uid=obj["uid"], category=obj.get("category"),
                            links={row["link_label"]: row["path"] for row in panels}))
    gallery = write_gallery(
        root / "看图" / scene_id / "构建观察.html", entries,
        title=f"场景 {scene_id}：构建观察",
        description="每张图依次显示原照片、来源投影、实际分割和覆盖前景。黄色框为实际输入域，红色十字为正提示点；缺失观察保留原因。",
        show_status=False)
    result = dict(scene_id=scene_id, target_count=len(entries), observation_count=len(rows),
                  gallery=gallery, reads_annotations=False, rows=rows)
    write(root / "看图" / scene_id / "构建观察.json", result)
    return result


def _paired_change_rows(metadata, masks, truth, known):
    """Count set differences; TP/FP deltas alone cannot recover these counts."""
    rows = []
    for before, after in PHOTO_PAIRS:
        old, new = np.asarray(masks[before], bool), np.asarray(masks[after], bool)
        added, removed = new & ~old, old & ~new
        row = dict(metadata, before=before, after=after, known_pixels=int(known.sum()),
                   added_unknown=int((added & ~known).sum()), removed_unknown=int((removed & ~known).sum()))
        if truth is None:
            row.update({key: None for key in CHANGE_COUNTS})
            row.update(gt_pixels=None, before_iou=None, after_iou=None, iou_delta=None)
        else:
            foreground, background = truth & known, ~truth & known
            row.update(added_true=int((added & foreground).sum()),
                       added_false=int((added & background).sum()),
                       lost_true=int((removed & foreground).sum()),
                       removed_false=int((removed & background).sum()),
                       gt_pixels=int(foreground.sum()))
            old_score, new_score = _binary_score(old, truth, known), _binary_score(new, truth, known)
            row.update(before_iou=old_score["iou"], after_iou=new_score["iou"],
                       iou_delta=(new_score["iou"] - old_score["iou"]
                                  if old_score["iou"] is not None and new_score["iou"] is not None else None))
            if (row["added_true"] - row["lost_true"] != new_score["tp"] - old_score["tp"]
                    or row["added_false"] - row["removed_false"] != new_score["fp"] - old_score["fp"]):
                raise AssertionError("Paired pixel sets disagree with the original photo metrics")
        rows.append(row)
    return rows


def _write_paired_changes(root, rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["object_id"] is not None and row["added_true"] is not None:
            grouped[(row["scene_id"], row["object_id"], row["scope"], row["before"], row["after"])].append(row)
    objects = []
    for (sid, object_id, scope, before, after), values in grouped.items():
        eligible = [row["iou_delta"] for row in values if row["iou_delta"] is not None]
        objects.append(dict(scene_id=sid, object_id=object_id, scope=scope, before=before, after=after,
                            source_view_count=len(values),
                            mean_counts={key: float(np.mean([row[key] for row in values]))
                                         for key in CHANGE_COUNTS},
                            mean_iou_delta=float(np.mean(eligible)) if eligible else None))
    summary = []
    groups = [("训练场景的留出照片", TRAIN_SCENES), ("评估场景", SCENES[2:])]
    groups += [(sid, (sid,)) for sid in SCENES]
    for label, scene_ids in groups:
        for scope in ("local", "written"):
            for before, after in PHOTO_PAIRS:
                selected = [row for row in rows if row["scene_id"] in scene_ids and row["scope"] == scope
                            and row["before"] == before and row["after"] == after and row["added_true"] is not None]
                units = [row for row in objects if row["scene_id"] in scene_ids and row["scope"] == scope
                         and row["before"] == before and row["after"] == after]
                deltas = [row["mean_iou_delta"] for row in units if row["mean_iou_delta"] is not None]
                summary.append(dict(group=label, scene_ids=list(scene_ids), scope=scope, before=before, after=after,
                                    source_view_count=len(selected), physical_object_count=len(units),
                                    source_view_pixel_totals={key: sum(row[key] for row in selected)
                                                             for key in CHANGE_COUNTS},
                                    mean_counts_per_physical_object={
                                        key: float(np.mean([row["mean_counts"][key] for row in units])) if units else None
                                        for key in CHANGE_COUNTS},
                                    mean_iou_delta=float(np.mean(deltas)) if deltas else None))
    payload = dict(domain="固定目标对应下，留出照片完整原图中的已知标注像素；未知区域变化单列",
                   definitions=dict(added_true="新方法新增的真实前景", added_false="新方法新增的误收",
                                    lost_true="新方法丢失的真实前景", removed_false="新方法移除的误收"),
                   aggregation="逐来源逐照片保存整数计数；同物理对象先平均其来源与照片，再对物理对象等权平均",
                   summary=summary, physical_objects=objects, rows=rows)
    write(Path(root) / "评价" / "配对变化.json", payload)
    return payload


def export_paired_changes(root=OUTPUT):
    """Read final saved members and fixed GT identities; do not refit or write members."""
    root = Path(root)
    report = read(root / "评价" / "汇总.json")
    fixed = read(root / "评价" / "固定目标对应.json")
    if report["observation_fingerprint"] != fixed["observation_fingerprint"]:
        raise ValueError("Final report and fixed target identities belong to different observations")
    identities = {(row["scene_id"], row["uid"]): row for row in fixed["objects"]}
    rows = []
    for sid in SCENES:
        directory = root / "场景" / sid
        manifest = read(directory / "目标.json")
        for obj in manifest["objects"]:
            uid, identity = obj["uid"], identities[(sid, obj["uid"])]
            members = {}
            for name in METHODS:
                with np.load(directory / "结果" / name / (uid + ".npz"), allow_pickle=False) as arrays:
                    members[name] = {key: np.asarray(arrays[key]) for key in ("local_selected", "written_members")}
            for view in obj["views"]:
                if view["role"] != "heldout":
                    continue
                annotation = _annotation(sid, view)
                truth = annotation["instance_ids"] == identity["instance_id"] if identity["status"] == "matched" else None
                with np.load(directory / "贡献" / (Path(view["image_name"]).stem + ".npz"), allow_pickle=False) as contribution:
                    ids = np.asarray(contribution["ids"])
                    positive = (ids >= 0) & (contribution["maximum"] > 0) & (contribution["opacity"] > 0)
                for scope, key in (("local", "local_selected"), ("written", "written_members")):
                    masks = {name: positive & np.isin(ids, members[name][key]) for name in METHODS}
                    metadata = dict(scene_id=sid, uid=uid, object_id=identity["object_id"], category=obj.get("category"),
                                    camera_uid=str(view["camera_uid"]), image_name=view["image_name"],
                                    scope=scope, status=identity["status"])
                    rows.extend(_paired_change_rows(metadata, masks, truth, annotation["known"]))
    return _write_paired_changes(root, rows)


def _evaluate(root, scenes, results, identities):
    photos, geometry_rows, gallery, paired = [], [], [], []
    review = read(root / "拟合" / "标注复核.json")
    excluded_counts = Counter((row["scene_id"], row["uid"]) for row in review["exclusions"])
    for sid, manifest in scenes.items():
        directory = root / "场景" / sid
        with np.load(directory / "geometry.npz", allow_pickle=False) as arrays:
            xyz, rgb3d = np.asarray(arrays["xyz"]), np.asarray(arrays["rgb"])
        mesh, mesh_reason = _mesh_domain(manifest, directory, xyz)
        for obj in manifest["objects"]:
            uid = obj["uid"]
            identity = identities[(sid, uid)]
            result = results[(sid, uid)]
            entry = dict(scene_id=sid, uid=uid, category=obj.get("category"),
                         status=identity["status"], links={})
            excluded = excluded_counts[(sid, uid)]
            if excluded:
                entry["quality_note"] = (f"{excluded} 条构建观察因目标对应不清未参与拟合；"
                                         "此处仍展示全部固定观察和结果。")
            construction = _construction_panels(root, sid, obj, manifest["gaussian_count"])
            entry["links"].update({row["link_label"]: row["path"] for row in construction})
            local = {name: result[name]["local_selected"] for name in METHODS}
            written = {name: result[name]["written_members"] for name in METHODS}
            path = root / "看图" / sid / uid / "三维.html"
            entry["links"]["三维旋转"] = pointcloud_viewer(path, xyz, rgb3d, local, written,
                                                         title=f"场景 {sid} / {uid} / 三维成员对照")
            for view in obj["views"]:
                if view["role"] != "heldout":
                    continue
                from PIL import Image
                with Image.open(local_path(view["rgb"])) as image:
                    rgb = np.asarray(image.convert("RGB"))
                annotation = load_annotation(sid, view["image_name"], (rgb.shape[1], rgb.shape[0]))
                truth = (annotation["instance_ids"] == identity["instance_id"]) if identity["status"] == "matched" else None
                frame = Path(view["image_name"]).stem
                with np.load(directory / "贡献" / (frame + ".npz"), allow_pickle=False) as contribution:
                    contributor = {key: np.asarray(contribution[key]) for key in ("ids", "maximum", "opacity")}
                positive = ((contributor["ids"] >= 0) & (contributor["maximum"] > 0)
                            & (contributor["opacity"] > 0))
                for kind, member_sets in (("local", local), ("written", written)):
                    masks, metrics = {}, {}
                    for name in METHODS:
                        masks[name] = positive & np.isin(contributor["ids"], member_sets[name])
                        metrics[name] = (_binary_score(masks[name], truth, annotation["known"])
                                         if truth is not None else {"iou": None})
                        photos.append(dict(scene_id=sid, uid=uid, object_id=identity["object_id"],
                                           category=obj.get("category"), camera_uid=str(view["camera_uid"]),
                                           image_name=view["image_name"], scope=kind, method=name,
                                           status=identity["status"], **metrics[name]))
                    paired.extend(_paired_change_rows(
                        dict(scene_id=sid, uid=uid, object_id=identity["object_id"], category=obj.get("category"),
                             camera_uid=str(view["camera_uid"]), image_name=view["image_name"],
                             scope=kind, status=identity["status"]), masks, truth, annotation["known"]))
                    filename = frame + ("-局部.png" if kind == "local" else "-写回.png")
                    scope_label = "局部选中" if kind == "local" else "实际写回"
                    entry["links"][frame + (" 局部" if kind == "local" else " 写回")] = photo_comparison(
                        path.parent / filename, rgb, annotation["known"], truth, masks, metrics=metrics,
                        title=f"场景 {sid} / {uid} / 留出照片 {frame} / {scope_label}")
            mesh_id = mesh["correspondence"].get(identity["instance_id"]) if mesh is not None else None
            for kind, member_sets in (("local", local), ("written", written)):
                for name in METHODS:
                    row = dict(scene_id=sid, uid=uid, object_id=identity["object_id"], category=obj.get("category"),
                               scope=kind, method=name, status="unknown", iou=None,
                               reason=identity.get("reason") or mesh_reason or "fixed_mesh_identity_unavailable")
                    if mesh_id is not None:
                        mapped = np.zeros(len(mesh["mapping"]), bool)
                        represented = mesh["mapping"] >= 0
                        member_mask = _mask(member_sets[name], manifest["gaussian_count"])
                        mapped[represented] = member_mask[mesh["mapping"][represented]]
                        score = _binary_score(mapped, mesh["target"] == mesh_id, mesh["known"])
                        for key in ("known", "gt", "predicted"):
                            score[key + "_vertices"] = score.pop(key + "_pixels")
                        row.update(status="matched", reason=None, mesh_instance_id=mesh_id,
                                   unmapped_gt_vertices=int(((mesh["target"] == mesh_id) & ~represented).sum()), **score)
                    geometry_rows.append(row)
            gallery.append(entry)
    write(root / "评价" / "留出照片.json", dict(
        domain="完整原图中全部已知官方标注像素，包括未被高斯覆盖的目标前景",
        projection=dict(
            source_rule="与早期可见性汇总及本轮 SceneRuntime.project 一致",
            rule="高斯编号有效、最大贡献大于零、像素总不透明度大于零，且最大贡献者属于待投影成员",
            expression="(ids >= 0) & (maximum > 0) & (opacity > 0) & isin(ids, members)",
            opacity_greater_than=0., maximum_contribution_greater_than=0.,
            note="上述条件只形成预测掩码，不缩小计分域；完整原图的已知标注仍参与计分"),
        rows=photos))
    write(root / "评价" / "三维.json", dict(
        domain="existing_full_labelled_mesh_unmapped_target_vertices_count_as_missed",
        used_for_fitting=False, identity="fixed_official_seed_instance_via_verified_aggregation_group",
        rows=geometry_rows))
    _write_paired_changes(root, paired)
    write_gallery(root / "看图" / "index.html", gallery)
    return photos, geometry_rows


def _aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row.get("iou") is not None and row.get("object_id"):
            grouped[(row["scene_id"], row["object_id"], row["scope"], row["method"])].append(row["iou"])
    # Same physical object with several automatic sources stays one statistical unit.
    object_rows = [dict(scene_id=sid, object_id=obj, scope=scope, method=method,
                        iou=float(np.mean(values)), source_view_count=len(values))
                   for (sid, obj, scope, method), values in grouped.items()]
    summary = []
    for split, scene_ids in (("train_heldout", TRAIN_SCENES), ("evaluation", SCENES[2:])):
        for scope in ("local", "written"):
            for method in METHODS:
                eligible = [row for row in object_rows if row["scene_id"] in scene_ids
                            and row["scope"] == scope and row["method"] == method]
                by_scene = defaultdict(list)
                for row in eligible:
                    by_scene[row["scene_id"]].append(row["iou"])
                summary.append(dict(split=split, scope=scope, method=method, objects=len(eligible),
                                    mean_iou=float(np.mean([r["iou"] for r in eligible])) if eligible else None,
                                    scene_macro_iou=float(np.mean([np.mean(v) for v in by_scene.values()])) if by_scene else None))
    return dict(summary=summary, physical_objects=object_rows,
                unknown_rows=sum(row.get("status") == "unknown" for row in rows),
                unscored_rows=sum(row.get("iou") is None for row in rows))


def fit_and_evaluate(root=OUTPUT):
    """Run once all fixed observations exist; no inference/training jobs are started."""
    root = Path(root)
    scenes, observations, fingerprint = _freeze_inputs(root)
    identities = _identities(root, scenes, fingerprint)
    records = _training_records(root, scenes, observations, identities)
    models = _fit(root, records)
    results, writeback = _assemble(root, scenes, observations, models)
    photos, geometry = _evaluate(root, scenes, results, identities)
    report = dict(observation_fingerprint=fingerprint, fixed_object_count=len(identities),
                  matched_objects=sum(row["status"] == "matched" for row in identities.values()),
                  unknown_objects=[row for row in identities.values() if row["status"] != "matched"],
                  training_observations=len(records), training_physical_objects=len({row["object_id"] for row in records}),
                  photo=_aggregate(photos), geometry=_aggregate(geometry), scene_writeback=writeback,
                  gallery=str(root / "看图" / "index.html"),
                  interpretation="two_training_scenes_small_mechanism_study_not_benchmark_claim")
    write(root / "评价" / "汇总.json", report)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(fit_and_evaluate(args.root))
