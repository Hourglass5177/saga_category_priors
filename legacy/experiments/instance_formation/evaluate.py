"""Frozen full-mesh ScanNet200 evaluation through the existing upstream adapter.

``fetch`` obtains small pinned evaluator/split sources. ``map`` creates a
geometry-only original-mesh-vertex -> prediction-point correspondence with an
explicit distance threshold. ``run`` reads frozen predictions, stages complete
mesh labels, calls the existing AP adapter, and reports head/common/tail and CAD
coverage groups. Scores are local protocol reproductions, not server results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from category_priors.evaluator import load_ply_xyz
from category_priors.gaussian_object_audit import _nearest_indices
from category_priors.instance_formation.data import instance_class_map, taxonomy
from category_priors.instance_formation.shape_bank import file_sha256
from category_priors.joint_instance.evaluation import load_frozen_predictions, export_scannet200
from category_priors.joint_instance.official_evaluation import (
    _constants, fetch_scannet_evaluator, run_official,
)
from category_priors.scannet import apply_transform, read_axis_alignment


_SPLITS_RELATIVE = "BenchmarkScripts/ScanNet200/scannet200_splits.py"
_GROUP_CONSTANTS = {"head": "HEAD_CATS_SCANNET_200", "common": "COMMON_CATS_SCANNET_200",
                    "tail": "TAIL_CATS_SCANNET_200"}


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _fingerprint(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_sha256(path)}


def fetch_sources(cache_dir, revision="3830fce7f8b2e48ef047ef7fd76ea5f62903f51c"):
    evaluator = fetch_scannet_evaluator(cache_dir, revision=revision)
    root = evaluator.parents[2]
    manifest_path = root / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    url = f"https://raw.githubusercontent.com/ScanNet/ScanNet/{manifest['revision']}/{_SPLITS_RELATIVE}"
    with urlopen(Request(url, headers={"User-Agent": "instance-formation-evaluation"}), timeout=30) as response:
        content = response.read()
    target = root / _SPLITS_RELATIVE
    if target.exists() and target.read_bytes() != content:
        raise ValueError("Cached category splits differ from the pinned upstream source")
    target.write_bytes(content)
    record = {"path": _SPLITS_RELATIVE, "url": url, "sha256": file_sha256(target)}
    manifest["files"] = [row for row in manifest["files"] if row["path"] != _SPLITS_RELATIVE] + [record]
    _write_json(manifest_path, manifest)
    return {"evaluator_path": str(evaluator), "class_splits": str(target), "revision": manifest["revision"]}


def _matrix(path):
    if path is None:
        return np.eye(4)
    path = Path(path)
    matrix = (np.load(path, allow_pickle=False) if path.suffix == ".npy"
              else np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.float64))
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Coordinate transforms must be finite 4 x 4 matrices")
    return matrix


def create_mapping(prediction_ply, mesh_ply, output, *, max_distance,
                   prediction_transform=None, mesh_transform=None, mesh_metadata=None):
    """Reuse existing nearest-neighbour correspondence without consulting labels."""
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("An explicit positive max_distance in metres is required")
    if mesh_transform is not None and mesh_metadata is not None:
        raise ValueError("Choose an explicit mesh transform or ScanNet axisAlignment metadata")
    output = Path(output).resolve()
    if output.suffix != ".npy":
        raise ValueError("Mapping output must end in .npy")
    metadata_path = output.with_suffix(".json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError("Use a new mapping output path to preserve correspondence provenance")
    transform_prediction = _matrix(prediction_transform)
    transform_mesh = read_axis_alignment(mesh_metadata) if mesh_metadata else _matrix(mesh_transform)
    prediction_xyz = apply_transform(load_ply_xyz(prediction_ply), transform_prediction)
    mesh_xyz = apply_transform(load_ply_xyz(mesh_ply), transform_mesh)
    if not np.isfinite(prediction_xyz).all() or not np.isfinite(mesh_xyz).all():
        raise ValueError("Geometry must contain only finite coordinates")
    mapping, distances = _nearest_indices(mesh_xyz, prediction_xyz, max_distance)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, mapping)
    represented = mapping >= 0
    report = {"schema": "instance_formation_mesh_mapping_v1",
              "direction": "original_mesh_vertex_to_frozen_prediction_point", "geometry_only": True,
              "mesh": _fingerprint(mesh_ply), "prediction_geometry": _fingerprint(prediction_ply),
              "mapping": _fingerprint(output), "max_distance_m": float(max_distance),
              "prediction_transform": transform_prediction.tolist(), "mesh_transform": transform_mesh.tolist(),
              "mesh_vertices": len(mesh_xyz), "prediction_points": len(prediction_xyz),
              "represented_vertices": int(represented.sum()), "unrepresented_vertices": int((~represented).sum()),
              "unrepresented_policy": "prediction_background_with_all_GT_vertices_retained",
              "median_mapped_distance_m": float(np.median(distances[represented])) if represented.any() else None}
    _write_json(metadata_path, report)
    return report


def _resolve(base, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _gt_labels(row, base, mesh_vertices):
    """Read explicit mesh-order labels or derive them from raw ScanNet groups."""
    encoded = row.get("gt_encoded")
    raw = row.get("gt_scannet")
    if (encoded is None) == (raw is None):
        raise ValueError("Each scene needs exactly one of gt_encoded or gt_scannet")
    if encoded is not None:
        path = _resolve(base, encoded)
        if not row.get("gt_source"):
            raise ValueError("gt_encoded requires an explicit gt_source description")
        labels = np.loadtxt(path, dtype=np.int64, ndmin=1)
        source = {"kind": "caller_supplied_raw_semantic_times_1000_plus_instance",
                  "declaration": row["gt_source"], "encoded_file": _fingerprint(path)}
    else:
        aggregation = _resolve(base, raw["aggregation"])
        segments = _resolve(base, raw["segments"])
        label_map = _resolve(base, raw["label_map"])
        classes = instance_class_map(aggregation, label_map)
        groups = json.loads(aggregation.read_text(encoding="utf-8"))["segGroups"]
        segment_ids = np.asarray(json.loads(segments.read_text(encoding="utf-8"))["segIndices"], dtype=np.int64)
        if segment_ids.shape != (mesh_vertices,):
            raise ValueError("ScanNet segments do not align with the full original mesh")
        labels = np.zeros(mesh_vertices, dtype=np.int64)
        assigned = np.zeros(mesh_vertices, dtype=bool)
        vocab = taxonomy()
        for group in groups:
            instance = int(group.get("objectId", group["id"])) + 1
            if not 0 < instance < 1000:
                raise ValueError("ScanNet encoded instance IDs must be between 1 and 999")
            selected = np.isin(segment_ids, group["segments"])
            if (assigned & selected).any():
                raise ValueError("Overlapping ScanNet aggregation groups are ambiguous")
            assigned |= selected
            class_index = classes[instance]
            if class_index >= 0 and vocab["class_names"][class_index] not in {"wall", "floor"}:
                labels[selected] = vocab["label_ids"][class_index] * 1000 + instance
        source = {"kind": "ScanNet_full_mesh_aggregation_segments_and_raw_TSV_id",
                  "aggregation": _fingerprint(aggregation), "segments": _fingerprint(segments),
                  "label_map": _fingerprint(label_map), "semantic_column": "id",
                  "unknown_and_wall_floor_policy": "zero_void"}
    if labels.shape != (mesh_vertices,) or (labels < 0).any():
        raise ValueError("GT labels must preserve every original mesh vertex and contain nonnegative IDs")
    if ((labels > 0) & ((labels < 1000) | (labels % 1000 == 0))).any():
        raise ValueError("Nonzero GT must encode raw_semantic_id * 1000 + a positive instance ID")
    allowed = np.array([0] + taxonomy()["label_ids"])
    if not np.isin(labels // 1000, allowed).all():
        raise ValueError("GT semantic IDs are outside the explicit ScanNet200 raw-ID vocabulary")
    return labels, source


def _load_groups(source):
    source = Path(source).resolve()
    values = _constants(source, set(_GROUP_CONSTANTS.values()))
    groups = {name: list(values[constant]) for name, constant in _GROUP_CONSTANTS.items()}
    flat = sum(groups.values(), [])
    if len(flat) != len(set(flat)) or set(flat) != set(taxonomy()["class_names"]):
        raise ValueError("Head/common/tail groups must partition the exact 200-class taxonomy")
    provenance = _fingerprint(source)
    manifest_path = source.parents[2] / "source_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        matching = next((item for item in manifest["files"] if item["path"] == _SPLITS_RELATIVE), None)
        if matching is None or matching["sha256"] != provenance["sha256"]:
            raise ValueError("Category splits changed after the pinned-source download")
        provenance.update(url=matching["url"], revision=manifest["revision"])
    return groups, provenance


def _coverage(shape_bank=None, coverage_classes=None):
    if shape_bank is not None and coverage_classes is not None:
        raise ValueError("Provide either shape_bank or coverage_classes")
    if shape_bank is not None:
        root = Path(shape_bank)
        manifest = json.loads((root / "index.json").read_text(encoding="utf-8"))
        if file_sha256(root / "bank.npz") != manifest["array_sha256"]:
            raise ValueError("Shape-bank checksum mismatch")
        with np.load(root / "bank.npz", allow_pickle=False) as arrays:
            indices = np.unique(arrays["class_ids"])
        names = [manifest["class_names"][int(index)] for index in indices]
        provenance = {"kind": "actual_shape_bank_class_ids", "bank_manifest": _fingerprint(root / "index.json")}
    elif coverage_classes is not None:
        path = Path(coverage_classes)
        names = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(names, list):
            raise ValueError("Coverage JSON must be a list of exact class names")
        provenance = {"kind": "explicit_predeclared_coverage_classes", "file": _fingerprint(path)}
    else:
        return None, {"kind": "unavailable_no_declared_shape_coverage"}
    if len(names) != len(set(names)) or not set(names) <= set(taxonomy()["class_names"]):
        raise ValueError("Coverage classes must be distinct names from ScanNet200")
    return set(names), provenance


def summarize_groups(metrics, groups, covered):
    classes = metrics["classes"]
    selections = {"all_object_classes": list(classes), **groups}
    if covered is not None:
        selections.update(covered_classes=sorted(covered), uncovered_classes=sorted(set(classes) - covered))
    result = {}
    for name, names in selections.items():
        names = [item for item in names if item in classes]
        valid = [item for item in names if classes[item]["ap"] is not None]
        result[name] = {"class_names": names, "defined_class_count": len(names), "classes_with_GT": len(valid),
                        "absent_GT_classes": [item for item in names if item not in valid]}
        for source, key in (("ap", "AP_50_90"), ("ap50%", "AP50"), ("ap25%", "AP25")):
            present = [classes[item][source] for item in names if classes[item][source] is not None]
            result[name][key] = float(np.mean(present)) if present else None
    return result


def run_evaluation(manifest_path, evaluator_path, output, *, class_splits=None,
                   shape_bank=None, coverage_classes=None):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    base = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["scenes"]
    if not rows or len({row["scene_id"] for row in rows}) != len(rows):
        raise ValueError("Evaluation requires a nonempty unique scene list")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty evaluation output directory to prevent stale scene/mask contamination")
    vocab = taxonomy()
    if "label_ids" in manifest and manifest["label_ids"] != vocab["label_ids"]:
        raise ValueError("Manifest label IDs disagree with the ordered ScanNet200 vocabulary")
    # Freeze/load every prediction before opening any evaluation annotations.
    predictions, input_records = {}, {}
    for row in rows:
        sid = row["scene_id"]
        if re.fullmatch(r"scene\d{4}_\d{2}", sid) is None:
            raise ValueError("The upstream ScanNet evaluator requires sceneXXXX_XX identifiers")
        path = _resolve(base, row["prediction"])
        prediction = load_frozen_predictions(path)
        if prediction.scene_id != sid or (prediction.class_ids >= 200).any():
            raise ValueError("Frozen prediction scene identity/classes do not match the manifest")
        predictions[sid] = prediction
        input_records[sid] = {"prediction": _fingerprint(path)}
    evaluator_path = Path(evaluator_path).resolve()
    split_path = Path(class_splits) if class_splits else evaluator_path.parent.parent / "ScanNet200/scannet200_splits.py"
    groups, split_source = _load_groups(split_path)
    covered, coverage_source = _coverage(shape_bank, coverage_classes)
    prediction_dir, gt_dir = output / "predictions", output / "gt"
    prediction_dir.mkdir(parents=True, exist_ok=True); gt_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        sid = row["scene_id"]
        mesh = _resolve(base, row["mesh_ply"])
        mesh_vertices = len(load_ply_xyz(mesh))
        mapping_path = _resolve(base, row["mesh_mapping"])
        mapping = np.load(mapping_path, allow_pickle=False)
        if mapping.dtype.kind not in "iu" or mapping.shape != (mesh_vertices,):
            raise ValueError("Mesh mapping must be integer and cover every original mesh vertex")
        prediction = predictions[sid]
        if (mapping < -1).any() or (mapping >= len(prediction.instance_ids)).any():
            raise ValueError("Mapping references a nonexistent frozen prediction point")
        metadata_path = _resolve(base, row["mapping_metadata"]) if row.get("mapping_metadata") else mapping_path.with_suffix(".json")
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (metadata.get("schema") != "instance_formation_mesh_mapping_v1" or
                    metadata["mapping"]["sha256"] != file_sha256(mapping_path) or
                    metadata["mesh"]["sha256"] != file_sha256(mesh) or
                    metadata["prediction_points"] != len(prediction.instance_ids)):
                raise ValueError("Mapping provenance does not match this mesh/prediction domain")
            mapping_source = {"kind": "geometry_mapping_manifest_verified", "metadata": _fingerprint(metadata_path),
                              "max_distance_m": metadata["max_distance_m"],
                              "prediction_geometry": metadata["prediction_geometry"]}
        elif row.get("mapping_provenance"):
            mapping_source = {"kind": "caller_declared_preexisting_mapping", "declaration": row["mapping_provenance"]}
        else:
            raise ValueError("Preexisting mappings need mapping_metadata or explicit mapping_provenance")
        labels, source = _gt_labels(row, base, mesh_vertices)
        np.savetxt(gt_dir / f"{sid}.txt", labels, fmt="%d")
        export_scannet200(prediction, prediction_dir, label_ids=vocab["label_ids"], point_indices=mapping)
        input_records[sid].update(mesh=_fingerprint(mesh), mapping=_fingerprint(mapping_path),
                                 mapping_provenance=mapping_source, GT_source=source,
                                 mesh_vertices=mesh_vertices, mapped_vertices=int((mapping >= 0).sum()),
                                 unmapped_GT_vertices_retained=int((mapping < 0).sum()))
    report = run_official(prediction_dir, gt_dir, evaluator_path, output / "ap.json")
    report.update(scope="caller_declared_full_mesh_scene_subset_not_automatically_full_benchmark",
                  input_manifest=_fingerprint(manifest_path), scene_inputs=input_records,
                  class_split_source=split_source, coverage_source=coverage_source,
                  groups=summarize_groups(report["metrics"], groups, covered),
                  sparse_reference_evaluation=False,
                  mapping_policy="unmapped_mesh_vertices_remain_in_GT_and_receive_background_prediction")
    _write_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--cache-dir", type=Path, required=True)
    fetch.add_argument("--revision", default="3830fce7f8b2e48ef047ef7fd76ea5f62903f51c")
    mapping = sub.add_parser("map")
    mapping.add_argument("--prediction-ply", type=Path, required=True)
    mapping.add_argument("--mesh-ply", type=Path, required=True)
    mapping.add_argument("--max-distance", type=float, required=True)
    mapping.add_argument("--prediction-transform", type=Path)
    mapping.add_argument("--mesh-transform", type=Path)
    mapping.add_argument("--mesh-metadata", type=Path, help="ScanNet text metadata containing axisAlignment")
    mapping.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--evaluator-path", type=Path, required=True)
    run.add_argument("--class-splits", type=Path)
    run.add_argument("--shape-bank", type=Path)
    run.add_argument("--coverage-classes", type=Path)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        result = fetch_sources(args.cache_dir, args.revision)
    elif args.command == "map":
        result = create_mapping(args.prediction_ply, args.mesh_ply, args.output, max_distance=args.max_distance,
                                prediction_transform=args.prediction_transform, mesh_transform=args.mesh_transform,
                                mesh_metadata=args.mesh_metadata)
    else:
        report = run_evaluation(args.manifest, args.evaluator_path, args.output, class_splits=args.class_splits,
                                shape_bank=args.shape_bank, coverage_classes=args.coverage_classes)
        result = {"protocol": report["protocol"], "official_server_result": report["official_server_result"],
                  "report": str(args.output.resolve() / "report.json"), "groups": report["groups"]}
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
