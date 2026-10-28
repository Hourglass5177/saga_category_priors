"""ScanNet++ 84-class targets with untruncated ambiguous memberships.

Read official metadata and segments, never plane IDs or rendered GT as image
evidence. Reference semantics: scannetpp/scannetpp semantic/transforms/mesh.py
supports overlapping annotation groups. Here all alternatives are retained in
CSR form; a single-label consumer must ignore ambiguous points, not overwrite
them with the last/smallest object. This is not a ScanNet200 evaluation adapter.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np


def taxonomy84(raw_root):
    metadata = Path(raw_root) / "metadata"
    names = (metadata / "semantic_benchmark/top100_instance.txt").read_text().splitlines()
    if len(names) != 84 or len(set(names)) != 84:
        raise ValueError("Expected official ordered 84 instance classes")
    with (metadata / "semantic_benchmark/map_benchmark.csv").open(newline="") as stream:
        mapping = {row["class"]: row["instance_map_to"].strip() for row in csv.DictReader(stream)}
    all_instances = set((metadata / "instance_classes.txt").read_text().splitlines())
    all_semantics = set((metadata / "semantic_classes.txt").read_text().splitlines())
    return names, mapping, all_semantics - all_instances


def segment_memberships(groups, names, mapping, stuff_classes):
    membership, objects, background_groups = {}, [], []
    seen = set()
    for group in groups:
        if group["id"] in seen:
            raise ValueError("Repeated original annotation ID")
        seen.add(group["id"])
        raw = group["label"]
        if raw in stuff_classes:
            instance = 0
            background_groups.append(group["id"])
        else:
            instance = len(objects) + 1
            # Official map_semantic.map_classes treats an empty CSV cell as
            # identity mapping; literal 'None' excludes the benchmark label.
            mapped = mapping.get(raw, raw) or raw
            if mapped == "None":
                mapped = ""
            objects.append(dict(instance_id=instance, annotation_id=group["id"], object_id=group.get("objectId"),
                raw_label=raw, benchmark_label=mapped or None,
                class_id=names.index(mapped) if mapped in names else -1,
                original_segments=len(group["segments"])))
        for segment in group["segments"]:
            membership.setdefault(int(segment), set()).add(instance)
    return membership, objects, background_groups


def encode_memberships(segment_ids, membership, valid=None):
    """No maximum label count. Ambiguous and unknown points never become bg."""
    valid = np.ones(len(segment_ids), bool) if valid is None else np.asarray(valid, bool)
    unique, inverse = np.unique(segment_ids, return_inverse=True)
    alternatives = [sorted(membership.get(int(segment), ())) for segment in unique]
    lengths = np.asarray([len(row) for row in alternatives], np.int64)[inverse]
    lengths[~valid] = 0
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    values = np.empty(offsets[-1], np.int32)
    strict = np.full(len(segment_ids), -1, np.int64)
    for index, position in enumerate(inverse):
        if lengths[index]:
            candidates = alternatives[position]
            values[offsets[index]:offsets[index+1]] = candidates
            if len(candidates) == 1:
                strict[index] = candidates[0]
    return strict, offsets, values


def prepare_scannetpp_targets(scene_root, output, max_distance=.05, *, geometry_path=None):
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    from category_priors.scannetpp_saga import official_training_scene
    from .data import read_gaussians
    root, output = Path(scene_root), Path(output)
    preparation = json.loads((root / "scene_preparation_manifest.json").read_text())
    if preparation.get("kind") != "scannetpp_shared_training_scene" or preparation.get("coordinate_system") != "ScanNet++ aligned metric mesh and per-frame aligned_pose":
        raise ValueError("Requires the dedicated aligned ScanNet++ reconstruction")
    sid = preparation["scene_id"]
    if sid not in {"00777c41d4", "00a231a370"}:
        raise ValueError("Only the two authorized training scenes are enabled")
    raw_root = Path(preparation["official_train_list"]).parent.parent
    official_training_scene(raw_root, sid)
    names, mapping, stuff = taxonomy84(raw_root)
    groups = json.loads(Path(preparation["annotations"]["instances"]).read_text())["segGroups"]
    segments = np.asarray(json.loads(Path(preparation["annotations"]["segments"]).read_text())["segIndices"], np.int64)
    # This geometry is used only for correspondence; plane/semantic fields are ignored.
    mesh = PlyData.read(preparation["source"]["mesh"], mmap="r")
    vertices = np.column_stack([mesh["vertex"][axis] for axis in ("x", "y", "z")])
    if len(vertices) != len(segments):
        raise ValueError("Mesh vertex order domain and original segment labels differ")
    membership, objects, background = segment_memberships(groups, names, mapping, stuff)
    geometry = Path(geometry_path) if geometry_path is not None else root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    xyz, _, _, _ = read_gaussians(geometry)
    distance, nearest = cKDTree(vertices).query(xyz.numpy(), workers=4)
    strict, offsets, allowed = encode_memberships(segments[nearest], membership, distance <= max_distance)
    count = len(objects)
    unambiguous = np.bincount(strict[strict >= 0], minlength=count+1)
    possible = np.bincount(allowed, minlength=count+1)
    for item in objects:
        i = item["instance_id"]
        item.update(unambiguous_gaussians=int(unambiguous[i]), possible_gaussians=int(possible[i]),
                    no_reconstructed_members=bool(possible[i] == 0))
    output.mkdir(parents=True, exist_ok=True)
    path = output / (sid+".npz")
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, instance_ids=strict, instance_classes=np.asarray([o["class_id"] for o in objects], np.int64),
        weights=(strict >= 0).astype(np.float32), allowed_instance_offsets=offsets,
        allowed_instance_ids=allowed, nearest_mesh_vertex=nearest, correspondence_distance=distance.astype(np.float32))
    summary = dict(scene_id=sid, protocol="scannetpp_84_training_targets_not_official_evaluation", classes=names,
        raw_groups=len(groups), foreground_objects=count, background_annotation_ids=background,
        unknown_class_objects=sum(o["class_id"] < 0 for o in objects), objects=objects,
        no_reconstructed_member_ids=[o["instance_id"] for o in objects if o["no_reconstructed_members"]],
        ambiguous_gaussians=int((np.diff(offsets) > 1).sum()), unannotated_or_distant_gaussians=int((np.diff(offsets) == 0).sum()),
        distant_gaussians=int((distance > max_distance).sum()), max_memberships=int(np.diff(offsets).max(initial=0)),
        gaussian_count=len(xyz), minimum_object_slots=count, max_distance=max_distance,
        ambiguous_policy="all candidate memberships retained without truncation; strict IDs=-1, weights=0 until a set-valued training objective is enabled",
        source_geometry=str(geometry), source_annotations=preparation["annotations"],
        taxonomy_source=str(raw_root/"metadata/semantic_benchmark/map_benchmark.csv"),
        official_training_list=preparation["official_train_list"], image_evidence_from_gt=False,
        learning_ready=False, next="Validate reconstruction/image alignment, complete ambiguity-aware objective and measure full-object capacity after backbone A/B results")
    (output / (sid+".json")).write_text(json.dumps(summary, indent=2))
    return summary
