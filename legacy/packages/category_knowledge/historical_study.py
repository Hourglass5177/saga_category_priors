"""Known C4 regressions with original saved G2 and independent photo labels."""
from pathlib import Path
import numpy as np

from .io import read_json, write_json, load_bundle, save_bundle
from .types import TargetState, RegionGraph, MatchResult, MembershipDecision


def _resolve(value, config):
    text = str(value)
    old = "/root/autodl-tmp/saga"
    if text == old or text.startswith(old + "/"):
        return Path(config.get("legacy_project_root", "/home/hust/3dgs-research/cloud-root/autodl-tmp/saga")) / text[len(old):].lstrip("/")
    return Path(text)


def prepare_historical_study(config):
    """Build region inputs from real cached features without opening photo GT."""
    from .historical import load_camera_evidence
    from .regions import build_region_graph
    source, output = Path(config["root"]), Path(config["output"])
    index, plan = read_json(source / "index.json"), read_json(config["plan"])
    if index["initial_state"] != "original_saved_G2":
        raise ValueError("historical study requires the original saved automatic G2 branch")
    cases = {case["case_id"]: case for case in plan["local_cases"]}
    rows = []
    for row in index["targets"]:
        case_id, case = row["case_id"], cases[row["case_id"]]
        original, dest = source / case_id, output / case_id
        target = load_bundle(original / "target", TargetState)
        saved = _resolve(config.get("saved_root", target.metadata["source"]), config)
        if config.get("saved_root"):
            saved /= case_id
        with np.load(saved / "proposal.npz", allow_pickle=False) as archive:
            if not np.array_equal(target.initial_g2_ids, archive["G2"]):
                raise ValueError("historical G2 differs from its original saved proposal")
        with np.load(original / "features.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        with np.load(original / "candidates.npz", allow_pickle=False) as candidates:
            if any(not np.array_equal(arrays[key], candidates[key]) for key in ("original_ids", "xyz")):
                raise ValueError("historical frozen PartField changed original coordinates or IDs")
        graph = build_region_graph(target, arrays["original_ids"], arrays["xyz"], arrays["features"],
            current_owner=arrays.get("current_owner"), camera_evidence=load_camera_evidence(original / "observations.json"),
            boundary_labels=arrays.get("boundary_labels"), n_clusters=config.get("n_clusters", 32), random_state=0,
            metadata={"historical_case": case_id, "diagnostic_only": True, "partfield_features": "frozen_extracted"})
        save_bundle(target, dest / "target")
        save_bundle(graph, dest / "regions")
        views = [{"camera_uid": view["camera_uid"], "role": "construction_diagnostic" if n < 2 else "heldout",
                  "saved_arrays": str(saved / f"view-{n}.npz"),
                  "contributors": str(_resolve(view["contributors"], config))}
                 for n, view in enumerate(case["views"])]
        write_json(dest / "views.json", {"views": views})
        rows.append({**row, "observations": str(original / "observations.json"),
                     "features": str(original / "features.npz"),
                     "candidate_count": len(graph.original_ids), "region_count": graph.region_count})
    result = {"targets": rows, "initial_state": "original_saved_G2", "source_root": str(source),
              "evaluation_truth_read_during_preparation": False, "known_historical_diagnostic_only": True}
    write_json(output / "index.json", result)
    return result


def run_historical_study(config):
    from .scene_study import load_inference_assets, _sha
    from .pipeline import run_comparison
    root, output = Path(config["root"]), Path(config["output"])
    index = read_json(root / "index.json")
    model, metadata, reader, bank = load_inference_assets(config)
    rows = []
    for row in index["targets"]:
        case_id = row["case_id"]
        target, graph = load_bundle(root / case_id / "target", TargetState), load_bundle(root / case_id / "regions", RegionGraph)
        references = reader.retrieve(target, graph, top_k=config.get("top_k", 3)) if reader else bank
        dims = {g.text_features.shape[1] for g in [graph, *references] if g.text_features.shape[1]}
        if dims - {model.text_dim}:
            raise ValueError("historical query/reference text dimensions differ from the checkpoint")
        result = run_comparison(target, graph, references, model, output / case_id,
            **{key: config[key] for key in ("top_k", "time_limit", "change_weight") if key in config})
        write_json(output / case_id / "model.json", metadata)
        rows.append({"case_id": case_id, "target_uid": target.target_uid, "scope": target.scope_node,
            "modes": {mode: {"status": value["match"].status, "reason": value["match"].diagnostics.get("reason"),
                             "reference_uid": value["match"].reference_uid,
                             "original_G2_preserved": bool(np.array_equal(value["members"], target.initial_g2_ids)),
                             "added": len(np.setdiff1d(value["members"], target.initial_g2_ids)),
                             "removed": len(np.setdiff1d(target.initial_g2_ids, value["members"]))} for mode, value in result.items()}})
    report = {"root": str(root.resolve()), "objects": rows, "modes": ["generic", "node", "structure"],
              "setting": "known_historical_fixed_observations", "checkpoint": config["checkpoint"],
              "checkpoint_sha256": _sha(config["checkpoint"]), "adapter_stress_only": config.get("adapter_stress_only", False),
              "preservation_without_reference_is_fallback_not_structural_improvement": True,
              "evaluation_truth_read_during_inference": False}
    write_json(output / "comparison.json", report)
    return report


def evaluate_historical_study(config):
    from .evaluation import pixel_metrics
    from .solver import preserve_result
    from .integration import match_to_decision
    from .report import write_object_report
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(config["root"])
    index = read_json(root / "index.json")
    comparison = Path(config["comparison"]) if config.get("comparison") else None
    output = Path(config.get("output", comparison / "evaluation" if comparison else root / "baseline-evaluation"))
    saved_comparison = read_json(comparison / "comparison.json") if comparison else {}
    modes = saved_comparison.get("modes", ["g2"])
    objects = []
    for row in index["targets"]:
        case_id = row["case_id"]
        target, graph = load_bundle(root / case_id / "target", TargetState), load_bundle(root / case_id / "regions", RegionGraph)
        memberships = {"g2": target.initial_g2_ids}
        for mode in modes:
            if mode == "g2":
                continue
            with np.load(comparison / case_id / mode / "members.npz", allow_pickle=False) as archive:
                memberships[mode] = archive["original_ids"]
        metrics, images = {mode: [] for mode in modes}, []
        for n, view in enumerate(read_json(root / case_id / "views.json")["views"]):
            with np.load(view["saved_arrays"], allow_pickle=False) as arrays:
                rgb, truth, known, old = arrays["rgb"], arrays["foreground"].astype(bool), ~arrays["uncertain"].astype(bool), arrays["G2"].astype(bool)
            with np.load(view["contributors"], allow_pickle=False) as arrays:
                ids = arrays["contributor_ids"]
                valid = (ids >= 0) & (arrays["max_contribution"] > 0) & (arrays["opacity"] > 0)
            masks = {mode: valid & np.isin(ids, members) for mode, members in memberships.items()}
            if not np.array_equal(masks["g2"], old):
                raise ValueError(f"historical contributor projection does not reproduce saved G2: {case_id}/{view['camera_uid']}")
            before = pixel_metrics(old, truth, known)
            for mode in modes:
                after = pixel_metrics(masks[mode], truth, known)
                metrics[mode].append({"camera_uid": view["camera_uid"], "role": view["role"], "before": before, "after": after,
                    "delta_iou": after["iou"]-before["iou"] if before["iou"] is not None and after["iou"] is not None else None,
                    "saved_G2_projection_exact": True, "ground_truth": "original_manual_scope_foreground_excluding_uncertain"})
            fig, axes = plt.subplots(1, len(masks)+1, figsize=(5*(len(masks)+1), 5))
            axes[0].imshow(rgb)
            axes[0].set_title("Original RGB")
            for axis, (mode, mask) in zip(axes[1:], masks.items()):
                axis.imshow(rgb)
                overlay = np.zeros((*mask.shape, 4), np.float32)
                overlay[mask] = [.1, .5, 1., .4]
                overlay[mask & ~old] = [.1, .95, .3, .55]
                overlay[~mask & old] = [1., .2, .15, .55]
                axis.imshow(overlay)
                axis.set_title(mode)
            for axis in axes:
                axis.axis("off")
            fig.suptitle(f"{case_id} | {view['camera_uid']} | {view['role']} | original saved G2")
            path = output / case_id / f"view-{n}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=100, bbox_inches="tight")
            plt.close(fig)
            images.append({"path": str(path.resolve()), "camera_uid": view["camera_uid"], "role": view["role"], "label": "Saved G2 and matched membership"})
        results = {}
        for mode in modes:
            if mode == "g2":
                match = preserve_result(graph, "original_saved_G2_baseline_only")
                decision = match_to_decision(target, graph, match)
            else:
                match = load_bundle(comparison / case_id / mode / "match", MatchResult)
                decision = load_bundle(comparison / case_id / mode / "decision", MembershipDecision)
            results[mode] = {"pixel_views": metrics[mode], "original_G2_preserved": bool(np.array_equal(memberships[mode], target.initial_g2_ids)),
                             "added": len(np.setdiff1d(memberships[mode], target.initial_g2_ids)),
                             "removed": len(np.setdiff1d(target.initial_g2_ids, memberships[mode])),
                             "reference_uid": match.reference_uid, "status": match.status,
                             "fallback_reason": match.diagnostics.get("reason"), "scoped_3d_truth": "unavailable"}
            write_object_report(output / case_id / mode, target, graph, match, decision, metrics={"object": results[mode]}, views=images)
        objects.append({"case_id": case_id, "scope": target.scope_node, "methods": results})
    report = {"objects": objects, "baseline_only": comparison is None,
              "adapter_stress_only": saved_comparison.get("adapter_stress_only", False),
              "known_historical_diagnostic_only": True, "original_saved_G2_preserved_as_baseline": True,
              "preservation_without_reference_is_fallback_not_structural_improvement": True,
              "scoped_3d_truth": "unavailable; common-coordinate membership visualization only"}
    write_json(output / "metrics.json", report)
    return report
