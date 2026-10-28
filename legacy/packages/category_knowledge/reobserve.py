"""One real camera, one SAM refinement, and sequential file-based runtimes.

Runtime commands come only from explicit configuration. Model output supplies
data, never commands. A pending job or an ambiguous mask is not an observation.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import signal
import subprocess

import numpy as np

from .io import load_bundle, read_json, save_bundle, write_json
from .types import RegionGraph


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def xyz_digest(xyz):
    return hashlib.sha256(np.ascontiguousarray(xyz, dtype="<f4").tobytes()).hexdigest()


def validate_update(request, target, previous, updated):
    """An update can expand recall, but cannot rename points or reuse a view."""
    camera = request["camera_uid"]
    old = {row["camera_uid"] for row in previous.evidence_refs}
    new = {row["camera_uid"] for row in updated.evidence_refs}
    if camera in old or camera in target.excluded_camera_ids:
        raise ValueError("reobservation camera must be new and cannot be heldout")
    if updated.target_uid != target.target_uid or previous.target_uid != target.target_uid:
        raise ValueError("reobservation graph belongs to a different target")
    if new - old != {camera} or not old <= new or new & set(target.excluded_camera_ids):
        raise ValueError("reobservation must preserve old views and add exactly the selected camera")
    if int(updated.metadata.get("local_refinement_count", 0)) > 1:
        raise ValueError("at most one local refinement is allowed")
    if not np.isin(np.union1d(previous.original_ids, target.initial_g2_ids), updated.original_ids).all():
        raise ValueError("reobservation must retain the old candidate domain and every G2 member")
    _, before, after = np.intersect1d(previous.original_ids, updated.original_ids, return_indices=True)
    if not np.array_equal(previous.xyz[before], updated.xyz[after]):
        raise ValueError("frozen Gaussian coordinates changed during reobservation")
    if not np.array_equal(previous.current_owner[before], updated.current_owner[after]):
        raise ValueError("candidate recall cannot change existing scene ownership")
    return updated


def _camera_arrays(path, camera):
    data = arrays(path)
    value = data.get("camera_uid")
    if value is None or value.shape != () or str(value.item()) != camera:
        raise ValueError("camera arrays must explicitly identify the selected camera")
    return data


def anchored_refinement(target, request, projection):
    """Positive pixels must identify actual visible original identity anchors."""
    refinement = request.get("refinement")
    if not refinement or not len(target.identity_anchor_ids):
        return None
    points = np.asarray(refinement.get("point_coords", []), float)
    labels = np.asarray(refinement.get("point_labels", []))
    original = projection["original_ids"]
    if (points.ndim != 2 or points.shape[1] != 2 or labels.shape != (len(points),)
            or not np.isfinite(points).all() or not np.isin(labels, [0, 1]).all()
            or not np.any(labels == 1)):
        raise ValueError("one refinement needs finite XY points with binary labels and a positive point")
    height, width = original.shape
    if np.any(points < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
        raise ValueError("refinement points must lie inside the selected image")
    x, y = points.astype(np.int64).T
    positive = labels == 1
    anchors = np.intersect1d(target.identity_anchor_ids, target.initial_g2_ids)
    actual = np.isin(original[y, x], anchors) & (projection["maximum"][y, x] > 0) & (projection["opacity"][y, x] > 0)
    if not actual[positive].all():
        return None
    box = refinement.get("box")
    if box is not None:
        box = np.asarray(box, float)
        if box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError("refinement box must be absolute XYXY within the camera image")
        box = box.tolist()
    return {"point_coords": points.tolist(), "point_labels": labels.astype(int).tolist(),
            "box": box, "multimask_output": True}


def select_refined_mask(proposal_index, mask_arrays, refinement, shape):
    """Never compare text-presence scores with refinement IoU predictions."""
    points = np.asarray(refinement["point_coords"]).astype(np.int64)
    labels = np.asarray(refinement["point_labels"], bool)
    x, y = points.T
    valid = []
    for proposal in proposal_index["proposals"]:
        if proposal.get("source") != "sam3_refine" or proposal.get("metadata", {}).get("score_kind") != "predicted_mask_iou":
            continue
        mask = np.asarray(mask_arrays[proposal["key"]], bool)
        score = float(proposal["score"])
        if mask.shape != shape or not np.isfinite(score):
            raise ValueError("SAM refinement mask shape or score is invalid")
        if np.array_equal(mask[y, x], labels):
            valid.append((score, proposal, mask))
    if not valid:
        return None
    best = max(row[0] for row in valid)
    tied = [row for row in valid if abs(row[0] - best) <= 1e-6]
    if any(not np.array_equal(row[2], tied[0][2]) for row in tied[1:]):
        return None
    return tied[0][1], tied[0][2]


def _command(runtime, config_path):
    python, script = str(runtime["python"]), str(runtime["entry_script"])
    prefix = runtime.get("launcher_argv")
    if prefix is None:
        prefix = [python, script]
    else:
        if not isinstance(prefix, list) or not prefix or not all(isinstance(x, str) for x in prefix):
            raise ValueError("launcher_argv must be an explicit argument list")
        replacements = {"{python}": python, "{entry_script}": script}
        prefix = [replacements.get(token, token) for token in prefix]
        if python not in prefix or script not in prefix:
            raise ValueError("launcher_argv must include {python} and {entry_script}")
    return [*prefix, "extract", "--config", str(config_path)]


def _run_stage(name, runtime, config, root, job):
    path = root / "configs" / f"{name}.json"
    write_json(path, config)
    command = _command(runtime, path)
    row = {"name": name, "argv": command, "status": "running"}
    job["stages"].append(row)
    write_json(root / "job.json", job)
    environment = os.environ.copy()
    environment.update({str(k): str(v) for k, v in runtime.get("env", {}).items()})
    # Each process exits before the next starts, releasing its model/GPU state.
    with (root / f"{name}.log").open("w", encoding="utf-8") as log:
        process_options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                           else {"start_new_session": True})
        process = subprocess.Popen(command, cwd=runtime.get("cwd"), env=environment,
            stdout=log, stderr=subprocess.STDOUT, shell=False,
            **process_options)
        try:
            returncode = process.wait(timeout=float(runtime.get("timeout_seconds", 1800)))
        except subprocess.TimeoutExpired:
            # A PartField stage may have its own worker. Kill only this stage's
            # child process group/tree, never other jobs on the shared device.
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=log, stderr=subprocess.STDOUT, check=False, shell=False)
            else:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
            row.update(status="failed", reason="stage_timeout", returncode=process.returncode)
            write_json(root / "job.json", job)
            raise
    row.update(returncode=returncode, status="complete" if returncode == 0 else "failed")
    write_json(root / "job.json", job)
    if returncode:
        raise RuntimeError(f"reobservation stage {name} failed; see {root / (name + '.log')}")


def _merge_observations(index, new_index, graph, target, camera, output):
    old_path, new_path = Path(index).resolve(), Path(new_index).resolve()
    old = read_json(old_path)["observations"]
    new = read_json(new_path)["observations"]
    cameras = [row["camera_uid"] for row in old]
    if (len(set(cameras)) != len(cameras) or set(cameras) != {r["camera_uid"] for r in graph.evidence_refs}
            or set(cameras) & set(target.excluded_camera_ids)):
        raise ValueError("saved observations must match the original construction graph, once per camera")
    if len(new) != 1 or new[0]["camera_uid"] != camera or camera in cameras:
        raise ValueError("measured observation must be exactly the selected new camera")
    rows = []
    for path, records in ((old_path, old), (new_path, new)):
        for row in records:
            row = dict(row)
            for key in ("arrays", "input"):
                if row.get(key):
                    row[key] = str((path.parent / row[key]).resolve())
            rows.append(row)
    write_json(output, {"observations": rows, "new_camera_uid": camera})


def _preserve_candidates(path, regions, observation_index):
    """Preserve owner labels and split measured 2D boundaries before clustering."""
    from .historical import load_camera_evidence
    values = arrays(path)
    original = values["original_ids"]
    _, old, new = np.intersect1d(regions.original_ids, original, return_indices=True)
    if len(old) != len(regions.original_ids) or not np.array_equal(values["xyz"][new].astype(np.float32), regions.xyz[old]):
        raise ValueError("candidate export replaced original Gaussian coordinates or IDs")
    owner = values.get("current_owner", np.full(len(original), -1, np.int64))
    if "current_owner" in values and not np.array_equal(owner[new], regions.current_owner[old]):
        raise ValueError("configured baseline disagrees with original candidate ownership")
    owner[new] = regions.current_owner[old]
    values["current_owner"] = owner
    boundaries = []
    for row in load_camera_evidence(observation_index):
        boundary = np.full(len(original), -1, np.int64)
        _, destination, source = np.intersect1d(original, row["original_ids"], return_indices=True)
        visible = np.asarray(row["visible_mass"])[source]
        for label, name in ((1, "target_mass"), (2, "external_mass"), (3, "conflict_mass")):
            mass = np.asarray(row.get(name, np.zeros(len(row["original_ids"]))))[source]
            selected = (mass >= .5) & (mass >= .5 * visible) & (visible > 0)
            boundary[destination[selected]] = label
        boundaries.append(boundary)
    values["boundary_labels"] = np.column_stack(boundaries)
    np.savez_compressed(path, **values)


def execute_reobservation(request, target, regions, config, output):
    """Return a rebuilt graph, or None for pending/unknown without new evidence.

    Required config: runtime.{native,sam,partfield,cpu} with python/entry_script,
    scene_spec, scene_assets, scene_xyz, observations. Stage-specific options
    live under sam, partfield, candidates and regions. Paths share one runtime
    filesystem namespace; optional launchers receive an argv list, never a shell.
    """
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    camera = request["camera_uid"]
    old_cameras = {row["camera_uid"] for row in regions.evidence_refs}
    if camera in old_cameras or camera in target.excluded_camera_ids:
        raise ValueError("reobservation camera must be new and cannot be heldout")
    if request.get("max_new_views", 1) != 1 or request.get("max_local_refinements", 1) != 1:
        raise ValueError("reobservation budget is one new camera and one local refinement")
    write_json(root / "request.json", request)
    save_bundle(target, root / "target")
    save_bundle(regions, root / "original-regions")
    missing = [key for key in ("scene_spec", "scene_assets", "scene_xyz", "observations") if not config.get(key)]
    for name, key in (("partfield", "source_root"), ("partfield", "checkpoint")):
        if not config.get(name, {}).get(key):
            missing.append(f"{name}.{key}")
    runtimes = config.get("runtime", {})
    for name in ("native", "sam", "partfield", "cpu"):
        for key in ("python", "entry_script"):
            if not runtimes.get(name, {}).get(key):
                missing.append(f"runtime.{name}.{key}")
    job = {"status": "pending_configuration" if missing else "running", "missing": missing,
           "camera_uid": camera, "target_uid": target.target_uid, "stages": [],
           "max_new_views": 1, "max_local_refinements": 1, "observation_added": False}
    write_json(root / "job.json", job)
    if missing:
        return None
    def stage(name, runtime, values):
        _run_stage(name, runtimes[runtime], values, root, job)
    def unknown(reason):
        job.update(status="unknown", reason=reason)
        write_json(root / "job.json", job)
        return None
    common = {"scene_spec": str(Path(config["scene_spec"]).resolve()),
              "scene_assets": str(Path(config["scene_assets"]).resolve()), "camera_uid": camera}
    try:
        # The actual camera RGB and original contribution IDs ground all prompts.
        stage("project", "native", {**common, "kind": "project", "target": str(root / "target"), "output": str(root / "projection")})
        projection = _camera_arrays(root / "projection/camera.npz", camera)
        refinement = anchored_refinement(target, request, projection)
        if refinement is None:
            return unknown("positive_prompt_has_no_visible_original_identity_anchor")
        stage("sam", "sam", {**config.get("sam", {}), "kind": "sam", "camera_uid": camera,
            "image": str(root / "projection/rgb.png"), "phrases": [], "refinement": refinement,
            "output": str(root / "sam")})
        proposal_index = read_json(root / "sam/proposals.json")
        if proposal_index.get("camera_uid") != camera:
            raise ValueError("SAM output camera differs from the requested camera")
        selected = select_refined_mask(proposal_index, arrays(root / "sam/masks.npz"), refinement, projection["original_ids"].shape)
        if selected is None:
            return unknown("no_unique_identity_consistent_refinement")
        proposal, mask = selected
        np.savez_compressed(root / "selected-mask.npz", mask=mask, camera_uid=np.asarray(camera))
        write_json(root / "selected-mask.json", {"camera_uid": camera, "proposal": proposal,
            "identity_anchor_ids": np.unique(projection["original_ids"][mask & np.isin(projection["original_ids"], target.identity_anchor_ids)]),
            "selection": "unique_best_identity_consistent_refinement_iou", "local_refinement_count": 1})
        external = request.get("external_masks", config.get("external_masks", []))
        for row in external:
            data = _camera_arrays(row["path"], camera)
            if data[row["key"]].shape != mask.shape:
                raise ValueError("external mask does not share the selected camera raster")
        stage("measure", "native", {**common, "kind": "measure", "output": str(root / "measured"),
            "target_masks": [{"path": str(root / "selected-mask.npz"), "key": "mask"}], "external_masks": external})
        _merge_observations(config["observations"], root / "measured/observations.json", regions, target, camera, root / "observations.json")
        source = regions.original_ids
        if config.get("source"):
            source = np.union1d(source, arrays(config["source"])["original_ids"])
        np.savez_compressed(root / "source.npz", original_ids=source)
        projection_meta = read_json(root / "projection/projection.json")
        stage("candidates", "cpu", {**config.get("candidates", {}), "kind": "candidates",
            "target": str(root / "target"), "scene_xyz": str(Path(config["scene_xyz"]).resolve()), "source": str(root / "source.npz"),
            "observations": str(root / "observations.json"), "output": str(root / "candidates.npz"),
            "baseline": str(Path(config["baseline"]).resolve()) if config.get("baseline") else None,
            "expected_scene_xyz_sha256": projection_meta["scene_xyz_sha256"]})
        _preserve_candidates(root / "candidates.npz", regions, root / "observations.json")
        stage("partfield", "partfield", {**config.get("partfield", {}), "kind": "partfield",
            "input": str(root / "candidates.npz"), "output": str(root / "features.npz")})
        # The frozen encoder must preserve every original ID and coordinate.
        candidate, encoded = arrays(root / "candidates.npz"), arrays(root / "features.npz")
        for key in ("original_ids", "xyz"):
            if not np.array_equal(candidate[key], encoded[key]):
                raise ValueError(f"PartField changed point-aligned {key}")
        encoded.update(current_owner=candidate["current_owner"], boundary_labels=candidate["boundary_labels"])
        np.savez_compressed(root / "features.npz", **encoded)
        stage("regions", "cpu", {**config.get("regions", {}), "kind": "regions", "target": str(root / "target"),
            "features": str(root / "features.npz"), "observations": str(root / "observations.json"), "output": str(root / "regions")})
        updated = load_bundle(root / "regions", RegionGraph)
        updated.metadata.update(local_refinement_count=1, reobservation_kind="executed", new_camera_uid=camera,
            reobservation_job=str(root / "job.json"), shared_across_modes=True)
        validate_update(request, target, regions, updated)
        save_bundle(updated, root / "regions")
        job.update(status="complete", observation_added=True, regions=str(root / "regions"), local_refinement_count=1)
        write_json(root / "job.json", job)
        return updated
    except Exception as error:
        job.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(root / "job.json", job)
        raise


def precomputed_reobservation(request, target, regions, config, output):
    """Explicit camera-indexed replay, never an executed real observation."""
    root = Path(output)
    write_json(root / "request.json", request)
    mapping = config.get("regions_by_camera", {})
    path = mapping.get(request["camera_uid"])
    if path is None and config.get("camera_uid") == request["camera_uid"]:
        path = config.get("regions")
    if path is None:
        write_json(root / "job.json", {"status": "pending_precomputed_graph", "camera_uid": request["camera_uid"],
            "setting": "precomputed_replay", "observation_added": False})
        return None
    updated = validate_update(request, target, regions, load_bundle(path, RegionGraph))
    updated.metadata.update(reobservation_kind="precomputed_replay", shared_across_modes=True,
                            new_camera_uid=request["camera_uid"])
    save_bundle(updated, root / "regions")
    write_json(root / "job.json", {"status": "complete", "setting": "precomputed_replay",
        "camera_uid": request["camera_uid"], "observation_added": True, "executed_new_model_calls": False})
    return updated
