"""Reproduce saved automatic observations on original scene Gaussian rows.

Preparation reads images, masks, contributions and automatic identities only.
Reference labels are opened solely by the separate evaluation entry point.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np

from .io import read_json, write_json, load_bundle, save_bundle
from .types import TargetState, RegionGraph, MembershipDecision
from .integration import build_g2_initial_snapshot, apply_membership_decisions


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _members(path, count):
    with np.load(path, allow_pickle=False) as values:
        result = values["members"]
    if result.dtype == bool:
        if result.shape != (count,):
            raise ValueError("source members differ from the original scene domain")
        result = np.flatnonzero(result)
    if result.ndim != 1 or result.dtype.kind not in "iu" or np.any(result < 0) or np.any(result >= count):
        raise ValueError("invalid original Gaussian members")
    return np.unique(result.astype(np.int64))


def project_saved(path, members):
    with np.load(path, allow_pickle=False) as values:
        return (values["maximum"] > 0) & (values["opacity"] > 0) & np.isin(values["ids"], members)


def prepare_scene(config):
    """Freeze every saved automatic object, then prepare selected query targets."""
    from ..effective_repair_core import g2_members
    from .scene import read_scene_xyz, export_candidates
    from .historical import load_camera_evidence
    from .regions import build_region_graph
    root, output, sid = Path(config["source_root"]), Path(config["output"]), config["scene_id"]
    directory = root / "场景" / sid
    if (output / "index.json").exists():
        raise FileExistsError("frozen scene index already exists; use it or choose a new output directory")
    manifest = read_json(directory / "目标.json")
    if manifest["scene_id"] != sid:
        raise ValueError("scene identity mismatch")
    xyz_path = directory / "geometry.npz"
    xyz = read_scene_xyz(xyz_path)
    count = len(xyz)
    if count != manifest["gaussian_count"]:
        raise ValueError("original Gaussian row count mismatch")
    selected = set(config["selected_uids"])
    if not selected <= {obj["uid"] for obj in manifest["objects"]}:
        raise ValueError("requested automatic target is absent")
    rows, targets, unprepared = [], [], []
    for obj in manifest["objects"]:
        uid = obj["uid"]
        dest = output / uid
        missing = []
        construction = [view for view in obj["views"] if view["role"] == "construction"]
        for view in construction:
            folder = directory / "观察" / uid / Path(view["image_name"]).stem
            status = read_json(folder / "observation.json").get("status") if (folder / "observation.json").is_file() else "missing"
            if status not in {"complete", "completed", "ok", "success"} or not (folder / "mass.npz").is_file():
                missing.append({"camera_uid": view["camera_uid"], "status": status})
        if missing or len(construction) != 2:
            if uid in selected:
                raise ValueError(f"selected target lacks two complete frozen observations: {uid}: {missing}")
            unprepared.append({"uid": uid, "reason": "two_complete_observations_unavailable", "observations": missing,
                               "scene_policy": "preserve_untreated_original_owner"})
            continue
        refs, inside, visible, anchors, sources = [], [], [], [], []
        views = []
        for view in obj["views"]:
            frame = Path(view["image_name"]).stem
            item = {**view, "projection": str(directory / "贡献" / (frame + ".npz"))}
            if view["role"] != "construction":
                views.append(item)
                continue
            folder = directory / "观察" / uid / frame
            observation = read_json(folder / "observation.json")
            if observation.get("status") not in {"complete", "completed", "ok", "success"}:
                raise ValueError(f"saved construction observation is incomplete: {uid}/{frame}")
            if observation["camera_uid"] != view["camera_uid"]:
                raise ValueError("saved camera identity mismatch")
            with np.load(folder / "mass.npz", allow_pickle=False) as mass:
                positive, seen = mass["positive"].copy(), mass["visible"].copy()
            if positive.shape != (count,) or seen.shape != (count,):
                raise ValueError("saved alpha contribution domain mismatch")
            inside.append(positive)
            visible.append(seen)
            anchor = observation.get("point", {}).get("gaussian_id")
            if anchor is not None:
                anchors.append(int(anchor))
            evidence = np.flatnonzero((seen > 0) | (positive > 0))
            dest.mkdir(parents=True, exist_ok=True)
            arrays = f"evidence-{frame}.npz"
            np.savez_compressed(dest / arrays, original_ids=evidence, target_mass=positive[evidence],
                                visible_mass=seen[evidence], external_mass=np.zeros(len(evidence), np.float32))
            refs.append({"camera_uid": view["camera_uid"], "arrays": arrays, "role": "construction",
                         "source_kind": "saved_automatic_SAM_alpha", "observation_uid": f"{sid}:{uid}:{frame}",
                         "metadata": {"saved_observation": str(folder / "observation.json"),
                                      "mask_exterior_is_external": False}})
            for path in (folder / "mass.npz", folder / "observation.json", folder / "prediction.npz"):
                sources.append({"path": str(path), "sha256": _sha(path)})
            views.append({**item, "observation": str(folder / "observation.json"),
                          "prediction": str(folder / "prediction.npz"), "actual_input": observation.get("actual_input")})
        if len(refs) != 2 or len({ref["camera_uid"] for ref in refs}) != 2:
            raise ValueError("this study requires exactly two saved construction cameras")
        g2 = g2_members(np.stack(inside), np.stack(visible))["members"]
        source = _members(obj["members_file"], count)
        target = TargetState(f"{sid}:saved-auto:{uid}", sid, obj["category"], g2,
            identity_anchor_ids=np.intersect1d(g2, np.asarray(anchors, np.int64)),
            physical_owner_uid=uid, category_hypotheses=[obj["category"]], observation_refs=refs,
            excluded_camera_ids=[view["camera_uid"] for view in views if view["role"] == "heldout"],
            metadata={"initial_state": "reconstructed_G2_from_saved_automatic_SAM_masses",
                      "source_target_uid": uid, "source_files": sources, "automatic_seed_point": obj["seed_point"],
                      "automatic_seed_view": obj["seed_view"], "matcher_training": False, "matcher_calibration": False,
                      "study_role": config.get("study_role", "existing_evaluation_scene_diagnostic"),
                      "previously_seen_in_research": True, "geometry_frozen": True})
        save_bundle(target, dest / "target")
        write_json(dest / "observations.json", {"observations": refs})
        write_json(dest / "views.json", {"views": views})
        np.savez_compressed(dest / "source.npz", original_ids=source)
        targets.append(target)
        rows.append({"uid": uid, "target_uid": target.target_uid, "category": obj["category"],
                     "target": f"{uid}/target", "selected": uid in selected,
                     "g2_count": len(g2), "source_count": len(source), "anchor_count": len(target.identity_anchor_ids)})
        print(f"frozen {uid}: G2={len(g2)} anchors={len(target.identity_anchor_ids)}", flush=True)
    baseline = read_json(manifest["baseline_file"])
    initial = build_g2_initial_snapshot(baseline, targets, scene_id=sid)
    write_json(output / "g2-scene.json", initial)
    labels = np.asarray(initial["payload"]["point_labels"], np.int64)
    for row, target in zip(rows, targets):
        if not row["selected"]:
            continue
        dest = output / row["uid"]
        evidence = load_camera_evidence(dest / "observations.json")
        source = _members(next(obj["members_file"] for obj in manifest["objects"] if obj["uid"] == row["uid"]), count)
        candidates = export_candidates(xyz, target, dest / "candidates.npz", source_ids=source,
            camera_evidence=evidence, current_owner=labels, k_neighbors=config.get("k_neighbors", 16))
        # Missing and mask-exterior evidence remains -1, not an external label.
        boundary = np.full((len(candidates["original_ids"]), len(evidence)), -1, np.int64)
        for column, obs in enumerate(evidence):
            _, dst, src = np.intersect1d(candidates["original_ids"], obs["original_ids"], return_indices=True)
            boundary[dst[obs["target_mass"][src] > 0], column] = 0
        candidates["boundary_labels"] = boundary
        np.savez_compressed(dest / "candidates.npz", **candidates)
        graph = build_region_graph(target, candidates["original_ids"], candidates["xyz"],
            camera_evidence=evidence, current_owner=candidates["current_owner"], boundary_labels=boundary,
            metadata={"preview_only": True, "partfield_features": "not_extracted"})
        save_bundle(graph, dest / "baseline-regions")
        row["candidate_count"] = len(graph.original_ids)
        owners = initial["payload"]["instances"]
        numeric = next((int(key) for key, meta in owners.items() if meta["object_uid"] == row["uid"]), None)
        exported = np.flatnonzero(labels == numeric) if numeric is not None else np.empty(0, np.int64)
        row["local_scene_g2_symmetric_difference"] = len(np.setxor1d(target.initial_g2_ids, exported))
        print(f"prepared {row['uid']}: candidates={len(graph.original_ids)}", flush=True)
    index = {"scene_id": sid, "targets": rows, "unprepared_context_objects": unprepared,
             "source_root": str(root), "source_manifest": str(directory / "目标.json"),
             "source_manifest_sha256": _sha(directory / "目标.json"), "initial_scene_sha256": _sha(output / "g2-scene.json"),
             "geometry": str(xyz_path), "geometry_xyz_sha256": hashlib.sha256(np.ascontiguousarray(xyz, dtype=np.float32).tobytes()).hexdigest(),
             "source_baseline": manifest["baseline_file"], "initial_state": "reconstructed_G2_from_saved_automatic_SAM_masses",
             "g2_rule": {"pooled_inside_min": .5, "pooled_inside_visible_ratio_min": .5, "minimum_members": 3},
             "study_role": config.get("study_role", "existing_evaluation_scene_diagnostic"),
             "used_for_matcher_training_or_calibration": False, "previously_seen_in_research": True,
             "selected_from_automatic_category": True, "evaluation_truth_read_during_preparation": False,
             "initial_scene_summary": initial["summary"]}
    write_json(output / "index.json", index)
    return index


def preview_scene(root):
    """Original RGB, saved SAM and G2 projections; same-coordinate 3D views."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from .solver import preserve_result
    from .integration import match_to_decision
    from .report import write_object_report
    root = Path(root)
    index = read_json(root / "index.json")
    rows = []
    for row in index["targets"]:
        if not row["selected"]:
            continue
        dest = root / row["uid"]
        target, graph = load_bundle(dest / "target", TargetState), load_bundle(dest / "baseline-regions", RegionGraph)
        output = dest / "baseline-preview"
        output.mkdir(parents=True, exist_ok=True)
        views = []
        for n, view in enumerate(read_json(dest / "views.json")["views"]):
            rgb = np.asarray(Image.open(view["rgb"]).convert("RGB"))
            g2 = project_saved(view["projection"], target.initial_g2_ids)
            fig, axes = plt.subplots(1, 3 if view["role"] == "construction" else 2, figsize=(16, 6))
            for axis in axes:
                axis.imshow(rgb)
                axis.axis("off")
            axes[0].set_title("Original RGB")
            if view["role"] == "construction":
                with np.load(view["prediction"], allow_pickle=False) as saved:
                    sam = saved["sam"].astype(bool)
                axes[1].imshow(np.dstack((np.full(sam.shape, .05), np.ones(sam.shape), np.full(sam.shape, .45), sam * .4)))
                point = (view.get("actual_input") or {}).get("point_image")
                if point:
                    axes[1].scatter(*point, c="#ff3555", s=24, marker="+")
                axes[1].set_title("Frozen automatic SAM / actual prompt")
            axes[-1].imshow(np.dstack((np.full(g2.shape, .1), np.full(g2.shape, .5), np.ones(g2.shape), g2 * .4)))
            axes[-1].set_title("Reconstructed G2 / saved dominant contributor")
            fig.suptitle(f"{index['scene_id']} {row['category']} | {view['camera_uid']} | {view['role']}")
            path = output / f"view-{n}.png"
            fig.savefig(path, dpi=100, bbox_inches="tight")
            plt.close(fig)
            views.append({"path": str(path.resolve()), "camera_uid": view["camera_uid"], "role": view["role"], "label": view["role"]})
        xyz, foreground = graph.xyz, np.isin(graph.original_ids, target.initial_g2_ids)
        center = (xyz.min(0) + xyz.max(0)) / 2
        radius = max(float(np.ptp(xyz, axis=0).max()) / 2, 1e-4)
        # Display sampling affects neither the candidate bundle nor membership/evaluation.
        rng = np.random.default_rng(0)
        chosen = np.sort(rng.choice(len(xyz), min(len(xyz), 30000), replace=False))
        fig = plt.figure(figsize=(15, 5))
        for n, (elev, azim) in enumerate(((20, 45), (20, 135), (75, 45))):
            axis = fig.add_subplot(1, 3, n + 1, projection="3d")
            local = chosen[~foreground[chosen]]
            axis.scatter(*xyz[local].T, c="#b9c1cb", s=1, alpha=.2, rasterized=True)
            local = chosen[foreground[chosen]]
            axis.scatter(*xyz[local].T, c="#197bce", s=2, alpha=.9, rasterized=True)
            axis.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius), zlim=(center[2]-radius, center[2]+radius))
            axis.set_box_aspect((1, 1, 1))
            axis.view_init(elev, azim)
            axis.set_axis_off()
            axis.set_title(f"G2 {len(target.initial_g2_ids)} / candidate {len(xyz)}")
        fig.suptitle(f"{index['scene_id']} {row['category']} | original Gaussian coordinates, common scale")
        path = output / "three-views.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        views.append({"path": str(path.resolve()), "label": "Three same-scale original-coordinate views"})
        match = preserve_result(graph, "CPU_baseline_preview_no_learned_inference")
        report = write_object_report(output, target, graph, match, match_to_decision(target, graph, match), views=views)
        rows.append({**row, "report": str(report), "views": views, "display_sample_count": len(chosen), "learned_inference": False})
    write_json(root / "baseline-preview.json", {"objects": rows})
    return rows


def load_inference_assets(config):
    """Load one CPU matcher and a bounded training-only reference index."""
    from .training import load_checkpoint
    from .io import load_knowledge_bank
    model, metadata = load_checkpoint(config["checkpoint"], device=config.get("device", "cpu"))
    reader, bank = None, None
    if config.get("feature_index"):
        from .streaming import IndexedKnowledgeStore
        from .streaming_retrieval import StreamingReferenceIndex
        store = IndexedKnowledgeStore(config["bank"], config["feature_index"], required_text_dim=model.text_dim)
        reader = StreamingReferenceIndex(store, config.get("retrieval_index", Path(config["feature_index"]).parent / "retrieval_index.npz"),
            progress_callback=lambda status: print(status, flush=True))
    else:
        bank = load_knowledge_bank(config["bank"])
    return model, metadata, reader, bank


def run_scene(config):
    """Apply three modes to identical frozen query graphs and one G2 scene."""
    from .historical import load_camera_evidence
    from .regions import aggregate_observations
    from .pipeline import run_comparison
    root, output = Path(config["root"]), Path(config["output"])
    index = read_json(root / "index.json")
    if index.get("initial_scene_sha256") and _sha(root / "g2-scene.json") != index["initial_scene_sha256"]:
        raise ValueError("frozen G2 scene snapshot changed")
    for field in ("bank", "checkpoint"):
        if not Path(config[field]).exists():
            raise FileNotFoundError(config[field])
    targets = [load_bundle(root / row["target"], TargetState) for row in index["targets"]]
    selected = [row for row in index["targets"] if row["selected"]]
    prepared = []
    for row in selected:
        dest = root / row["uid"]
        graph_path = Path(config.get("regions_by_uid", {}).get(row["uid"], dest / "regions"))
        graph = load_bundle(graph_path, RegionGraph)
        target = load_bundle(dest / "target", TargetState)
        if graph.metadata.get("preview_only") or not graph.feature_valid.any():
            raise ValueError("scene inference requires frozen PartField features, not a baseline preview graph")
        with np.load(dest / "candidates.npz", allow_pickle=False) as candidates:
            for key, value in (("original_ids", graph.original_ids), ("xyz", graph.xyz), ("current_owner", graph.current_owner)):
                if not np.array_equal(candidates[key], value):
                    raise ValueError(f"query graph changed frozen {key}")
        if {ref["camera_uid"] for ref in graph.evidence_refs} != {ref["camera_uid"] for ref in target.observation_refs}:
            raise ValueError("fixed comparison must use exactly the two saved construction cameras")
        observed, _ = aggregate_observations(target, graph.original_ids, graph.point_regions,
                                             load_camera_evidence(dest / "observations.json"))
        if not np.array_equal(observed, graph.observations):
            raise ValueError("query observations differ from the frozen automatic SAM contributions")
        prepared.append((row, graph_path))
    model, model_metadata, reader, bank = load_inference_assets(config)
    modes = ["generic", "node", "structure"]
    decisions = {mode: [] for mode in modes}
    object_rows = []
    for row, graph_path in prepared:
        destination = output / "objects" / row["uid"]
        arguments = {key: config[key] for key in ("top_k", "time_limit", "pose_hypotheses", "change_weight") if key in config}
        arguments.update(target=str(root / row["target"]), regions=str(graph_path), bank=config["bank"],
                         checkpoint=config["checkpoint"], output=str(destination), device=config.get("device", "cpu"), modes=modes)
        write_json(destination / "infer.json", arguments)
        target, graph = load_bundle(root / row["target"], TargetState), load_bundle(graph_path, RegionGraph)
        references = reader.retrieve(target, graph, top_k=config.get("top_k", 3)) if reader else bank
        dimensions = {value.text_features.shape[1] for value in [graph, *references] if value.text_features.shape[1]}
        if dimensions - {model.text_dim}:
            raise ValueError("query/reference text dimensions differ from the frozen checkpoint")
        results = run_comparison(target, graph, references, model, destination, modes=modes,
            **{key: config[key] for key in ("top_k", "time_limit", "pose_hypotheses", "change_weight") if key in config})
        write_json(destination / "model.json", model_metadata)
        statuses = {mode: {"status": value["match"].status, "members": len(value["members"]),
                           "reason": value["match"].diagnostics.get("reason"),
                           "reference_uid": value["match"].reference_uid} for mode, value in results.items()}
        for mode in modes:
            decisions[mode].append(load_bundle(destination / mode / "decision", MembershipDecision))
        object_rows.append({"uid": row["uid"], "target_uid": row["target_uid"], "comparison": str(destination), "modes": statuses})
    initial = read_json(root / "g2-scene.json")
    write_json(output / "scene/g2-scene.json", initial)
    scene_rows = {}
    for mode, values in decisions.items():
        assembled = apply_membership_decisions(initial["payload"], targets, values,
                                               scene_id=index["scene_id"], baseline_is_g2=True)
        write_json(output / "scene" / f"{mode}-scene.json", assembled)
        scene_rows[mode] = assembled["summary"]
    report = {"scene_id": index["scene_id"], "root": str(root.resolve()), "objects": object_rows,
              "modes": modes, "setting": "fixed_observations", "scene_summaries": scene_rows,
              "checkpoint": str(Path(config["checkpoint"]).resolve()), "checkpoint_sha256": _sha(config["checkpoint"]),
              "bank": str(Path(config["bank"]).resolve()), "study_role": index["study_role"],
              "feature_index": config.get("feature_index"), "retrieval_store_fingerprint": reader.store.fingerprint if reader else None,
              "evaluation_truth_read_during_inference": False, "untreated_context_policy": "preserve_frozen_initial_scene"}
    write_json(output / "comparison.json", report)
    return report


def _owner_members(payload, uid):
    numeric = next((int(key) for key, meta in payload["instances"].items() if meta.get("object_uid") == uid), None)
    return np.flatnonzero(np.asarray(payload["point_labels"]) == numeric) if numeric is not None else np.empty(0, np.int64)


def _reference_domain(manifest, xyz):
    """Verify the existing official full-mesh mapping; never fit a mapping."""
    spec = manifest["evaluation_3d"]
    digest = hashlib.sha256(np.ascontiguousarray(xyz, dtype=np.float32).tobytes()).hexdigest()
    if digest != spec.get("gaussian_xyz_sha256"):
        raise ValueError("reference mapping Gaussian order is unverified or incompatible")
    mapping = np.load(spec["mesh_mapping"], allow_pickle=False)
    with np.load(spec["mesh_target"], allow_pickle=False) as arrays:
        truth = arrays["instance_ids"]
    if (mapping.ndim != 1 or truth.shape != mapping.shape or mapping.dtype.kind not in "iu"
            or np.any(mapping < -1) or np.any(mapping >= len(xyz))):
        raise ValueError("reference mesh mapping is incompatible with the frozen scene")
    for name in ("aggregation", "segments"):
        if spec.get(name + "_sha256") and _sha(spec[name]) != spec[name + "_sha256"]:
            raise ValueError(f"official reference {name} changed")
    groups = read_json(spec["aggregation"])["segGroups"]
    segments = np.asarray(read_json(spec["segments"])["segIndices"])
    if segments.shape != truth.shape:
        raise ValueError("official segment vertex order or count differs from the reference mesh")
    unknown = spec.get("unknown_instance_ids", [-1])
    correspondence = {}
    for group in groups:
        selected = np.isin(segments, group["segments"])
        values = np.unique(truth[selected])
        if len(values) == 1 and values[0] not in unknown and np.array_equal(selected, truth == values[0]):
            correspondence[int(group["objectId"]) + 1] = int(values[0])
    return {"mapping": mapping, "target": truth, "known": ~np.isin(truth, unknown), "correspondence": correspondence}


def _paired_photos(root, row, comparison, modes, output):
    """Show all methods on the same saved camera raster without rerendering."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    target = load_bundle(root / row["target"], TargetState)
    members = {"g2": target.initial_g2_ids}
    for mode in modes:
        with np.load(comparison / "objects" / row["uid"] / mode / "members.npz", allow_pickle=False) as arrays:
            members[mode] = arrays["original_ids"]
    records = []
    for n, view in enumerate(read_json(root / row["uid"] / "views.json")["views"]):
        rgb = np.asarray(Image.open(view["rgb"]).convert("RGB"))
        masks = {mode: project_saved(view["projection"], values) for mode, values in members.items()}
        fig, axes = plt.subplots(1, len(members) + 1, figsize=(5 * (len(members) + 1), 5))
        axes[0].imshow(rgb)
        axes[0].set_title("Original RGB")
        for axis, (mode, mask) in zip(axes[1:], masks.items()):
            axis.imshow(rgb)
            overlay = np.zeros((*mask.shape, 4), np.float32)
            overlay[mask] = [.1, .5, 1., .4]
            overlay[mask & ~masks["g2"]] = [.1, .95, .3, .55]
            overlay[~mask & masks["g2"]] = [1., .2, .15, .55]
            axis.imshow(overlay)
            axis.set_title(mode + " | " + str(len(members[mode])) + " Gaussians")
        for axis in axes:
            axis.axis("off")
        fig.suptitle(f"{row['target_uid']} | {view['camera_uid']} | {view['role']} | blue retained / green added / red removed")
        path = output / row["uid"] / f"paired-photo-{n}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        records.append({"path": str(path.resolve()), "label": "Same-camera G2 / generic / node / structure",
                        "camera_uid": view["camera_uid"], "role": view["role"]})
    return records


def _scene_change_preview(xyz, before, scenes, output):
    """Compare physical owner identities, so numeric renumbering is no change."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    owners = sorted({meta["object_uid"] for payload in [before, *scenes.values()] for meta in payload["instances"].values()})
    owner_id = {uid: n for n, uid in enumerate(owners)}
    def labels(payload):
        result = np.full(len(xyz), -1, np.int32)
        raw = np.asarray(payload["point_labels"])
        for key, meta in payload["instances"].items():
            result[raw == int(key)] = owner_id[meta["object_uid"]]
        return result
    old, rng = labels(before), np.random.default_rng(0)
    context = np.sort(rng.choice(len(xyz), min(len(xyz), 20000), replace=False))
    center, radius = (xyz.min(0) + xyz.max(0)) / 2, max(float(np.ptp(xyz, axis=0).max()) / 2, 1e-4)
    fig = plt.figure(figsize=(15, 5 * len(scenes)))
    summary = {}
    for row, (mode, payload) in enumerate(scenes.items()):
        new = labels(payload)
        states = {"added": np.flatnonzero((old < 0) & (new >= 0)), "removed": np.flatnonzero((old >= 0) & (new < 0)),
                  "transferred": np.flatnonzero((old >= 0) & (new >= 0) & (old != new))}
        summary[mode] = {name: len(values) for name, values in states.items()}
        sampled = {name: values if len(values) <= 15000 else np.sort(rng.choice(values, 15000, replace=False))
                   for name, values in states.items()}
        for column, (elev, azim) in enumerate(((20, 45), (20, 135), (75, 45))):
            axis = fig.add_subplot(len(scenes), 3, row * 3 + column + 1, projection="3d")
            axis.scatter(*xyz[context].T, c="#aeb7c4", s=.6, alpha=.1, rasterized=True)
            for name, color in (("added", "#0aad5f"), ("removed", "#ed553b"), ("transferred", "#b055e8")):
                axis.scatter(*xyz[sampled[name]].T, c=color, s=3, alpha=.9, rasterized=True)
            axis.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius), zlim=(center[2]-radius, center[2]+radius))
            axis.set_box_aspect((1, 1, 1))
            axis.view_init(elev, azim)
            axis.set_axis_off()
            axis.set_title(f"{mode} +{summary[mode]['added']} -{summary[mode]['removed']} transfer {summary[mode]['transferred']}")
    fig.suptitle("Full scene owner changes from frozen G2 | green added / red released / purple transferred")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "scene-changes.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return {"path": str(path.resolve()), "counts": summary, "comparison_domain": "original_Gaussian_physical_owner_identity",
            "context_display_sample_count": len(context), "change_display_limit_per_state": 15000}


def evaluate_scene(config):
    """Open reference labels only after saving inference, or score G2 alone."""
    from experiments.observation_correction.data import load_annotation
    from .scene import read_scene_xyz
    from .evaluation import evaluate_mapped_membership, pixel_metrics, evaluate_scene_instances, evaluate_paired_scene_instances
    from .report import write_object_report
    from .types import MatchResult
    root = Path(config["root"])
    index = read_json(root / "index.json")
    comparison = Path(config["comparison"]) if config.get("comparison") else None
    output = Path(config.get("output", comparison / "evaluation" if comparison else root / "baseline-evaluation"))
    if comparison is not None:
        saved = read_json(comparison / "comparison.json")
        if saved["scene_id"] != index["scene_id"] or saved["setting"] != "fixed_observations":
            raise ValueError("scene evaluation requires this scene's frozen fixed comparison")
        modes = saved["modes"]
    else:
        modes = ["g2"]
    if index.get("source_manifest_sha256") and _sha(index["source_manifest"]) != index["source_manifest_sha256"]:
        raise ValueError("source manifest changed after scene freeze")
    manifest = read_json(index["source_manifest"])
    xyz = read_scene_xyz(index["geometry"])
    if hashlib.sha256(np.ascontiguousarray(xyz, dtype=np.float32).tobytes()).hexdigest() != index["geometry_xyz_sha256"]:
        raise ValueError("original Gaussian geometry changed after scene freeze")
    domain = _reference_domain(manifest, xyz)
    fixed_path = Path(config.get("fixed_identities", Path(index["source_root"]) / "评价/固定目标对应.json"))
    fixed = {(row["scene_id"], row["uid"]): row for row in read_json(fixed_path)["objects"]}
    classes = {int(group["objectId"]) + 1: group["label"] for group in read_json(manifest["evaluation_3d"]["aggregation"])["segGroups"]}
    initial = read_json(root / "g2-scene.json")["payload"]
    scenes = {mode: (initial if mode == "g2" else read_json(comparison / "scene" / f"{mode}-scene.json")["payload"]) for mode in modes}
    scene_metrics = {}
    for mode, payload in scenes.items():
        if mode == "g2":
            scene_metrics[mode] = evaluate_scene_instances(payload, domain["target"], known=domain["known"],
                scene_id=index["scene_id"], point_indices=domain["mapping"])
        else:
            scene_metrics[mode] = evaluate_paired_scene_instances(initial, payload, domain["target"], known=domain["known"],
                scene_id=index["scene_id"], point_indices=domain["mapping"])
    objects = []
    preview = read_json(root / "baseline-preview.json") if (root / "baseline-preview.json").is_file() else {"objects": []}
    preview_views = {row["uid"]: row["views"] for row in preview["objects"]}
    scene_preview = _scene_change_preview(xyz, initial, scenes, output) if comparison and config.get("previews", True) else None
    for row in index["targets"]:
        if not row["selected"]:
            continue
        if comparison and config.get("previews", True):
            preview_views[row["uid"]] = _paired_photos(root, row, comparison, modes, output)
        identity = fixed.get((index["scene_id"], row["uid"]))
        if not identity or identity["status"] != "matched":
            objects.append({"uid": row["uid"], "status": "unknown_fixed_identity"})
            continue
        official = int(identity["instance_id"])
        if official not in domain["correspondence"]:
            raise ValueError("fixed official identity has no verified full mesh aggregation correspondence")
        truth = domain["target"] == domain["correspondence"][official]
        target = load_bundle(root / row["target"], TargetState)
        with np.load(root / row["uid"] / "candidates.npz", allow_pickle=False) as arrays:
            candidate_ids = arrays["original_ids"]
        candidate_score = evaluate_mapped_membership(candidate_ids, candidate_ids, truth, domain["known"], domain["mapping"])
        represented = domain["mapping"] >= 0
        target_ids = np.unique(domain["mapping"][represented & truth & domain["known"]])
        external_ids = np.unique(domain["mapping"][represented & ~truth & domain["known"]])
        known_ids = np.union1d(target_ids, external_ids)
        oracle_ids = np.intersect1d(candidate_ids, target_ids)
        oracle = evaluate_mapped_membership(oracle_ids, oracle_ids, truth, domain["known"], domain["mapping"])
        candidate_diagnostic = {"reference_recall_upper_bound": candidate_score["before"]["recall"],
            "oracle_iou": oracle["before"]["iou"], "oracle_precision": oracle["before"]["precision"],
            "oracle_recall": oracle["before"]["recall"], "oracle_original_id_count": len(oracle_ids),
            "oracle_rule": "all_candidate_Gaussian_IDs_mapped_from_any_known_target_reference_vertex",
            "oracle_note": "mixed target/external mappings can give oracle false positives; recall is the strict IoU ceiling",
            "candidate_original_id_count": len(candidate_ids),
            "candidate_known_target_ids": len(np.intersect1d(candidate_ids, target_ids)),
            "candidate_known_external_ids": len(np.intersect1d(candidate_ids, external_ids)),
            "candidate_mixed_target_external_ids": len(np.intersect1d(candidate_ids, np.intersect1d(target_ids, external_ids))),
            "candidate_only_unknown_or_unrepresented_ids": len(np.setdiff1d(candidate_ids, known_ids)),
            "unreachable_known_target_vertices": candidate_score["before"]["fn"],
            "known_target_vertices": candidate_score["truth_known_count"], "evaluation_only": True}
        old_export = _owner_members(initial, row["uid"])
        results = {}
        for mode in modes:
            mode_path = comparison / "objects" / row["uid"] / mode if comparison else None
            if mode == "g2":
                members = target.initial_g2_ids
            else:
                with np.load(mode_path / "members.npz", allow_pickle=False) as arrays:
                    members = arrays["original_ids"]
            exported = _owner_members(scenes[mode], row["uid"])
            local = evaluate_mapped_membership(target.initial_g2_ids, members, truth, domain["known"], domain["mapping"])
            merged = evaluate_mapped_membership(old_export, exported, truth, domain["known"], domain["mapping"])
            view_metrics = []
            for view in read_json(root / row["uid"] / "views.json")["views"]:
                before = project_saved(view["projection"], target.initial_g2_ids)
                after = project_saved(view["projection"], members)
                annotations = load_annotation(index["scene_id"], view["image_name"], (before.shape[1], before.shape[0]),
                    annotation_root=config.get("annotation_root", "/mnt/data/3dgs-research/data/scannet-2d"), host=True)
                reference = annotations["instance_ids"] == official
                first = pixel_metrics(before, reference, annotations["known"])
                last = pixel_metrics(after, reference, annotations["known"])
                if first["truth_known_pixels"] == 0:
                    first["iou"] = last["iou"] = None
                view_metrics.append({"camera_uid": view["camera_uid"],
                    "role": "heldout" if view["role"] == "heldout" else "construction_diagnostic",
                    "before": first, "after": last,
                    "delta_iou": last["iou"]-first["iou"] if first["iou"] is not None and last["iou"] is not None else None})
            results[mode] = {"local_object_3d": local, "exported_owner_3d": merged, "pixel_views": view_metrics,
                             "local_scene_member_symmetric_difference": len(np.setxor1d(members, exported))}
            if mode != "g2":
                graph = load_bundle(comparison / "objects" / row["uid"] / "regions", RegionGraph)
                match = load_bundle(mode_path / "match", MatchResult)
                decision = load_bundle(mode_path / "decision", MembershipDecision)
                write_object_report(mode_path / "review", target, graph, match, decision,
                    metrics={"object": results[mode], "scene": scene_metrics[mode]}, views=preview_views.get(row["uid"], []))
        objects.append({"uid": row["uid"], "target_uid": row["target_uid"], "automatic_category": row["category"],
                        "official_instance_id": official, "official_label": classes.get(official),
                        "identity_rule": "fixed_automatic_seed_official_instance_verified_full_aggregation_group",
                        "candidate_reference_recall_upper_bound": candidate_score["before"]["recall"],
                        "candidate_reference_recall_is_evaluation_only": True,
                        "candidate_diagnostic": candidate_diagnostic, "methods": results})
    report = {"scene_id": index["scene_id"], "study_role": index["study_role"], "previously_seen_in_research": True,
              "used_for_matcher_training_or_calibration": False, "objects": objects, "scene": scene_metrics,
              "baseline_only": comparison is None, "reference_domain": "full_official_mesh_instances",
              "reference_vertex_count": len(domain["mapping"]), "unmapped_reference_vertices": int((domain["mapping"] < 0).sum()),
              "semantic_scope_note": "automatic table target retains official desk label; no GT category is supplied to inference",
              "scene_change_preview": scene_preview,
              "metrics_are_official_ap": False}
    write_json(output / "metrics.json", report)
    return report
