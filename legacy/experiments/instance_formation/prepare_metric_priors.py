"""Compute category size statistics from the declared ScanNet training split.

Raw mesh metres remain physical metres. Normalized CAD extents are never used.
One deterministically selected scan per physical scene prevents repeated scans
from counting the same physical objects several times. No dataset is downloaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from category_priors.instance_formation.data import instance_class_map, taxonomy, physical_id
from category_priors.instance_formation.shape_bank import file_sha256
from category_priors.scannet import load_mesh, apply_transform, pca_obb, read_axis_alignment


def _fingerprint(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_sha256(path)}


def canonical_training_scans(splits, split):
    if split not in {"train", "final_train"}:
        raise ValueError("Metric statistics may only use train or final_train")
    ids = splits[split]
    if not ids or any(not isinstance(sid, str) or re.fullmatch(r"scene\d{4}_\d{2}", sid) is None for sid in ids):
        raise ValueError("The selected training split must be a nonempty ScanNet scene-ID list")
    if len(ids) != len(set(ids)):
        raise ValueError("Training split contains duplicate scan IDs")
    physical = {physical_id(sid) for sid in ids}
    evaluation = {physical_id(sid) for sid in splits.get("evaluation", [])}
    if physical & evaluation:
        raise ValueError("Training metric priors cannot include evaluation physical scenes")
    if split == "train" and physical & {physical_id(sid) for sid in splits.get("development", [])}:
        raise ValueError("Train-only metric priors cannot include development physical scenes")
    selected = {}
    for sid in sorted(ids):
        selected.setdefault(physical_id(sid), sid)
    return list(selected.values()), [sid for sid in sorted(ids) if sid not in set(selected.values())]


def compute_metric_statistics(splits_path, scans_root, label_map_path, output, *,
                              split="train", min_vertices=3, minimum_extent_m=1e-5):
    if min_vertices < 3 or minimum_extent_m <= 0:
        raise ValueError("PCA OBB needs at least three vertices and a positive extent threshold")
    splits_path, scans_root, label_map_path, output = map(Path, (splits_path, scans_root, label_map_path, output))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    selected, omitted = canonical_training_scans(splits, split)
    vocab = taxonomy()
    dimensions = [[] for _ in vocab["class_names"]]
    samples, scene_sources, skipped = [], [], []
    for sid in selected:
        prefix = scans_root / sid / sid
        mesh = Path(str(prefix) + "_vh_clean_2.ply")
        metadata = Path(str(prefix) + ".txt")
        segments_path = Path(str(prefix) + "_vh_clean_2.0.010000.segs.json")
        aggregation = Path(str(prefix) + ".aggregation.json")
        # All required files are explicit; missing canonical scans are errors,
        # not silently replaced by an available rescan or a validation scene.
        for path in (mesh, metadata, segments_path, aggregation):
            if not path.is_file():
                raise FileNotFoundError(path)
        transform = read_axis_alignment(metadata)
        if not np.allclose(transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-3):
            raise ValueError(f"Non-rigid axisAlignment would change physical metric dimensions: {sid}")
        vertices, _ = load_mesh(mesh)
        vertices = apply_transform(vertices, transform)
        if not np.isfinite(vertices).all():
            raise ValueError(f"Non-finite raw mesh coordinates: {sid}")
        segment_ids = np.asarray(json.loads(segments_path.read_text(encoding="utf-8"))["segIndices"], dtype=np.int64)
        if segment_ids.shape != (len(vertices),):
            raise ValueError(f"Mesh and segment vertex order differ: {sid}")
        groups = json.loads(aggregation.read_text(encoding="utf-8"))["segGroups"]
        class_map = instance_class_map(aggregation, label_map_path)
        object_ids, used_segments = set(), set()
        for group in groups:
            object_id = int(group.get("objectId", group["id"]))
            if object_id in object_ids or used_segments & set(group["segments"]):
                raise ValueError(f"Duplicated physical object or overlapping aggregation groups: {sid}")
            object_ids.add(object_id); used_segments.update(group["segments"])
            category = class_map[object_id + 1]
            if category < 0 or vocab["class_names"][category] in {"wall", "floor"}:
                continue
            points = vertices[np.isin(segment_ids, group["segments"])]
            identity = f"{physical_id(sid)}:object-{object_id}"
            if len(points) < min_vertices:
                skipped.append({"physical_object_id": identity, "reason": "too_few_mesh_vertices"})
                continue
            extents, _, _ = pca_obb(points)
            extents = np.sort(extents)[::-1]
            if not np.isfinite(extents).all() or (extents < minimum_extent_m).any():
                skipped.append({"physical_object_id": identity, "reason": "degenerate_metric_extent"})
                continue
            dimensions[category].append(np.log(extents))
            samples.append({"physical_object_id": identity, "scan_id": sid,
                            "class_name": vocab["class_names"][category], "class_id": category,
                            "dimensions_m": extents.tolist(), "mesh_vertices": len(points)})
        scene_sources.append({"scene_id": sid, "physical_scene_id": physical_id(sid),
                              "mesh": _fingerprint(mesh), "metadata": _fingerprint(metadata),
                              "segments": _fingerprint(segments_path), "aggregation": _fingerprint(aggregation)})
    counts = np.array([len(items) for items in dimensions], dtype=np.int64)
    means, stds = np.zeros((len(dimensions), 3)), np.zeros((len(dimensions), 3))
    for index, values in enumerate(dimensions):
        if values:
            means[index] = np.mean(values, axis=0)
        if len(values) > 1:
            stds[index] = np.std(values, axis=0, ddof=1)
    result = {"schema": "instance_formation_class_metric_statistics_v1",
              "class_names": vocab["class_names"], "label_ids": vocab["label_ids"], "split": split,
              "coordinate_units": "metres_in_raw_ScanNet_meshes",
              "dimension_order": "descending_pca_obb_extent_metres",
              "physical_scene_policy": "lexicographically_first_declared_scan_per_physical_scene",
              "uncertainty": "sample_standard_deviation_of_log_dimensions; count_one_has_unknown_variance",
              "counts": counts.tolist(), "valid": (counts > 0).tolist(), "variance_valid": (counts > 1).tolist(),
              "log_dimensions_mean": means.tolist(), "log_dimensions_std": stds.tolist(),
              "source_splits": _fingerprint(splits_path), "label_map": _fingerprint(label_map_path),
              "selected_scans": selected, "omitted_repeat_scans": omitted, "scene_sources": scene_sources,
              "minimum_vertices": min_vertices, "minimum_extent_m": minimum_extent_m,
              "samples": samples, "skipped_objects": skipped,
              "normalized_CAD_dimensions_used": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "final_train"), default="train")
    parser.add_argument("--scans-root", type=Path, required=True)
    parser.add_argument("--label-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-vertices", type=int, default=3)
    args = parser.parse_args(argv)
    result = compute_metric_statistics(args.splits, args.scans_root, args.label_map, args.output,
                                        split=args.split, min_vertices=args.min_vertices)
    summary = {"output": str(args.output.resolve()), "split": args.split,
               "physical_scenes": len(result["selected_scans"]), "objects": sum(result["counts"]),
               "classes_with_metrics": sum(result["valid"]), "omitted_repeat_scans": len(result["omitted_repeat_scans"])}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
