"""Import the saved automatic SAM→G2 branch without opening evaluation labels."""
from pathlib import Path
import numpy as np

from .io import read_json, write_json, save_bundle
from .types import TargetState


HISTORICAL_SCOPES = {
    "original-C4-01": ("lampshade", "part", ["lampshade", "lamp shade"]),
    "original-C4-02": ("framed painting", "whole", ["framed painting", "wall picture"]),
    "original-C4-03": ("water bottle body and cap", "whole", ["water bottle", "bottle"]),
    "original-C4-04": ("desk telephone body and handset", "whole", ["desk telephone", "telephone"]),
}


def prepare_historical(plan_path, saved_root, output):
    """Save exact G2, original prompts/masks and sparse measured contributions.

    Historical view role strings are inaccurate: these are the automatic L-auto
    masks, not the manual contributors referenced elsewhere in the old plan.
    Only the first two views are imported. No foreground/uncertain array is read.
    """
    plan, root, output = read_json(plan_path), Path(saved_root), Path(output)
    rows = []
    for case in plan["local_cases"]:
        case_id = case["case_id"]
        if case_id not in HISTORICAL_SCOPES:
            continue
        source, dest = root / case_id, output / case_id
        dest.mkdir(parents=True, exist_ok=True)
        with np.load(source / "proposal.npz", allow_pickle=False) as arrays:
            g2, original = arrays["G2"].copy(), arrays["source"].copy()
            # A G0 member is not an independently established identity anchor.
            # Real source anchors are attached when the frozen reservoir is read.
            anchors = np.empty(0, np.int64)
        scope, kind, names = HISTORICAL_SCOPES[case_id]
        references = []
        for index, view in enumerate(case["views"][:2]):
            record = read_json(source / f"view-{index}.json")
            if record["camera_uid"] != view["camera_uid"]:
                raise ValueError("historical camera identity mismatch")
            with np.load(source / f"view-{index}-alpha.npz", allow_pickle=False) as arrays:
                visible, inside = arrays["visible"], arrays["inside"]
                valid = np.flatnonzero(visible > 0).astype(np.int64)
                np.savez_compressed(dest / f"camera-{index}.npz", original_ids=valid,
                                    visible_mass=visible[valid], target_mass=inside[valid])
            with np.load(source / f"view-{index}.npz", allow_pickle=False) as arrays:
                image_data = {name: arrays[name] for name in
                              ("rgb", "sam", "encoded_rgb", "actual_box_image_xyxy",
                               "actual_box_crop_xyxy", "positive_point_image_xy")}
                np.savez_compressed(dest / f"input-{index}.npz", **image_data)
            references.append({"camera_uid": view["camera_uid"], "role": "construction",
                               "source_kind": "historical_automatic_SAM", "observation_uid": f"{case_id}:I{index+1}",
                               "arrays": f"camera-{index}.npz", "input": f"input-{index}.npz",
                               "crop": record.get("crop"), "chosen_mask": record.get("chosen_mask"),
                               "source": str(source)})
        target = TargetState(case["candidate_uid"], case["scene_id"], scope, g2, anchors,
                             scope_kind=kind, category_hypotheses=names, observation_refs=references,
                             excluded_camera_ids=[v["camera_uid"] for v in case["views"][2:]],
                             metadata={"historical_case": case_id, "source": str(source),
                                       "diagnostic_only": True, "training_allowed": False,
                                       "geometry_frozen": True, "initial_state": "original_saved_G2",
                                       "identity_anchor_source": None,
                                       "scope_aliases": ["lamp shade", "shade"] if case_id == "original-C4-01" else [],
                                       "excluded_part_descriptions": ["cord", "cable", "wire"] if case_id == "original-C4-04" else []})
        save_bundle(target, dest / "target")
        np.savez_compressed(dest / "source.npz", original_ids=original)
        write_json(dest / "observations.json", {"observations": references})
        rows.append({"case_id": case_id, "target_uid": target.target_uid,
                     "target": f"{case_id}/target", "observations": f"{case_id}/observations.json",
                     "g2_count": len(g2), "source_count": len(original), "scope": scope})
    write_json(output / "index.json", {"targets": rows, "initial_state": "original_saved_G2"})
    return rows


def load_camera_evidence(index_path):
    path = Path(index_path)
    result = []
    for row in read_json(path)["observations"]:
        with np.load(path.parent / row["arrays"], allow_pickle=False) as arrays:
            result.append({**row, **{name: arrays[name].copy() for name in arrays.files}})
    return result


def prepare_candidate_inputs(target_index, scene_specs, *, k_neighbors=16):
    """Read scene PLY and source anchors in the native path namespace, on CPU."""
    from .io import load_bundle
    from .scene import read_scene_xyz, export_candidates
    index = Path(target_index)
    rows = read_json(index)["targets"]
    for scene_id, spec_path in scene_specs.items():
        spec = dict(spec_path) if isinstance(spec_path, dict) else read_json(spec_path)
        xyz = read_scene_xyz(spec["point_cloud_path"])
        reservoir = Path(spec["reservoir"])
        source_rows = read_json(reservoir / "reservoir.json")["candidates"]
        positions = {int(row["candidate_id"]): i for i, row in enumerate(source_rows)}
        with np.load(reservoir / "reservoir.npz", allow_pickle=False) as source_data:
            for row in rows:
                dest = (index.parent / row["target"]).parent
                target = load_bundle(dest / "target", TargetState)
                if target.scene_id != scene_id:
                    continue
                candidate_id = int(target.target_uid.rsplit(":", 1)[1])
                position = positions[candidate_id]
                anchors = source_data["anchor_ids"][source_data["anchor_indptr"][position]:source_data["anchor_indptr"][position+1]]
                target.identity_anchor_ids = np.intersect1d(anchors, target.initial_g2_ids)
                target.metadata["identity_anchor_source"] = str(reservoir)
                save_bundle(target, dest / "target")
                with np.load(dest / "source.npz", allow_pickle=False) as source:
                    original = source["original_ids"].copy()
                export_candidates(xyz, target, dest / "candidates.npz", source_ids=original,
                                  camera_evidence=load_camera_evidence(dest / "observations.json"),
                                  k_neighbors=k_neighbors, current_owner=source_data["b0_labels"])
    return rows
