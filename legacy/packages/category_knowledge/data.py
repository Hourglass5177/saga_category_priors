"""Real annotation adapters; no inferred segmentation is accepted as supervision.

``prepare_dataset`` takes kind, root, output, categories and splits. PartNet uses
official ``split_root/Chair.train.json`` rows (anno_id/model_id). StructureNet
uses those rows or an explicit ``split_files`` mapping plus ``identity_map``.
Tiny requires explicit split_files; it is marked adaptation_stress_only.
Optional ``point_features`` maps graph UID to an aligned N x 448 .npy file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .geometry import geometry_descriptors, normalization_parameters
from .io import read_json, save_bundle, write_json
from .pooling import pool_annotated_features
from .types import GEOMETRY_DIM, PART_DIM, KnowledgeGraph, RelationEdge

SOURCES = {
    "PartNet": "https://github.com/daerduoCarey/partnet_dataset",
    "StructureNet": "https://github.com/daerduoCarey/structurenet",
    "PartObjaverse-Tiny": "https://github.com/Pointcept/SAMPart3D/blob/main/PartObjaverse-Tiny/PartObjaverse-Tiny.md",
}


def _tree(root, name_key="name"):
    nodes, parents, paths, edges = [], [], [], []

    def visit(node, parent=None, path=()):
        index = len(nodes)
        name = str(node.get(name_key, node.get("name", ""))).strip()
        if not name or "id" not in node:
            raise ValueError("annotated hierarchy nodes require id and semantic name")
        nodes.append(node)
        parents.append(parent)
        paths.append("/".join((*path, name)))
        children = [visit(child, index, (*path, name)) for child in node.get("children", [])]
        for child in children:
            edges.append(RelationEdge(index, child, "parent", provenance="annotation"))
        for edge in node.get("edges", []):
            a, b = int(edge["part_a"]), int(edge["part_b"])
            if min(a, b) < 0 or max(a, b) >= len(children):
                raise ValueError("StructureNet edge indexes must refer to immediate children")
            kind = {"ADJ": "adjacent", "ROT_SYM": "rotational_symmetry",
                    "TRANS_SYM": "translational_symmetry", "REF_SYM": "reflection_symmetry"}.get(edge["type"], edge["type"])
            edges.append(RelationEdge(children[a], children[b], kind,
                                      {k: v for k, v in edge.items() if k not in {"part_a", "part_b", "type"}},
                                      provenance="annotation"))
        return index

    visit(root)
    node_ids = [str(n["id"]) for n in nodes]
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("annotation node IDs must be unique")
    return nodes, parents, paths, edges


def _graph(*, dataset, uid, concept, nodes, parents, paths, edges, xyz,
           labels, split, physical_uid, source, metadata=None, features=None):
    xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
    labels = np.asarray(labels, np.int64).reshape(-1)
    count = len(nodes)
    if not len(xyz) or len(labels) != len(xyz):
        raise ValueError("annotated nonempty points and part labels must align")
    if labels.min() < 0 or labels.max() >= count:
        raise ValueError("annotation labels reference an absent hierarchy node")
    if not np.isfinite(xyz).all():
        raise ValueError("annotation coordinates must be finite")
    # Internal nodes describe unions of their annotated descendants. Points
    # themselves retain their original leaf assignment, without duplication.
    descendant = [{i} for i in range(count)]
    for i in reversed(range(count)):
        if parents[i] is not None:
            descendant[parents[i]].update(descendant[i])
    geometry = np.zeros((count, GEOMETRY_DIM), np.float32)
    geometry_valid = np.zeros_like(geometry, bool)
    part_features = np.zeros((count, PART_DIM), np.float32)
    feature_valid = np.zeros(count, bool)
    normalization = normalization_parameters(xyz)
    if features is not None:
        features = np.asarray(features, np.float32)
        if features.shape != (len(xyz), PART_DIM) or not np.isfinite(features).all():
            raise ValueError("frozen point features must be aligned N x 448")
    for i, children in enumerate(descendant):
        selected = np.isin(labels, list(children))
        if selected.any():
            geometry[i] = geometry_descriptors(xyz[selected], np.zeros(selected.sum(), np.int64),
                                               normalization=normalization)[0]
            geometry[i, 9] = selected.mean()
            geometry_valid[i] = True
            if features is not None:
                mean = features[selected].mean(0)
                norm = np.linalg.norm(mean)
                if norm > 0:
                    part_features[i], feature_valid[i] = mean / norm, True
    missing = ["text_features"]
    if features is None:
        missing.append("partfield_features")
    if not physical_uid:
        missing.append("physical_object_uid")
    meta = dict(metadata or {})
    meta.update(split=split, physical_object_uid=physical_uid,
                annotation_source=source, part_semantic_paths=paths,
                missing_fields=missing, normalization=normalization)
    ids = [str(n["id"]) for n in nodes]
    return KnowledgeGraph(uid=uid, concept=concept, scope_node=ids[0],
                          part_names=[p.rsplit("/", 1)[-1].replace("_", " ") for p in paths],
                          part_ids=ids, parent_ids=[None if p is None else ids[p] for p in parents],
                          part_features=part_features, part_geometry=geometry, edges=edges,
                          feature_valid=feature_valid, geometry_valid=geometry_valid,
                          points=xyz, point_parts=labels,
                          provenance={"dataset": dataset, "url": SOURCES[dataset],
                                      "annotation_source": source, "physical_object_uid": physical_uid},
                          metadata=meta)


def _read_rows(path):
    path = Path(path)
    rows = read_json(path) if path.suffix == ".json" else path.read_text(encoding="utf-8").splitlines()
    if not isinstance(rows, list):
        raise ValueError(f"split must be a list: {path}")
    return [dict(row) if isinstance(row, dict) else {"anno_id": str(row).strip()} for row in rows if row]


def _split_rows(config, category, split):
    files = config.get("split_files", {})
    path = files.get(f"{category}.{split}", files.get(split))
    if path is None:
        if config.get("kind", "partnet").lower() == "structurenet" and "split_root" not in config:
            folder = Path(config["root"]) / f"{category.lower()}_hier"
            if not folder.is_dir():
                folder = Path(config["root"])
            path = folder / f"{split}.txt"
        else:
            root = Path(config.get("split_root", Path(config["root"]) / "stats/train_val_test_split"))
            path = root / f"{category}.{split}.json"
    rows = _read_rows(path)
    if config.get("partnet_split_root"):
        official = {str(row["anno_id"]): row for row in
                    _read_rows(Path(config["partnet_split_root"]) / f"{category}.{split}.json")}
        if any(str(row["anno_id"]) not in official for row in rows):
            raise ValueError("processed hierarchy split contains an object absent from the official PartNet split")
        rows = [{**official[str(row["anno_id"])], **row} for row in rows]
    return rows


def _identity(row, identity_map):
    explicit = row.get("physical_object_uid") or identity_map.get(str(row.get("anno_id", "")))
    if explicit:
        return str(explicit)
    model = row.get("model_id", row.get("shapenet_model_id"))
    return "ShapeNet:" + str(model) if model else ""


def _sample_mesh(path, count, rng):
    import trimesh
    mesh = trimesh.load(path, process=False, maintain_order=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    triangles = np.asarray(mesh.triangles)
    areas = np.asarray(mesh.area_faces)
    if not len(triangles) or areas.sum() <= 0:
        raise ValueError(f"mesh has no positive-area triangles: {path}")
    faces = rng.choice(len(triangles), count, p=areas / areas.sum())
    uv = rng.random((count, 2))
    root_u = np.sqrt(uv[:, :1])
    weights = np.concatenate([1 - root_u, root_u * (1 - uv[:, 1:]), root_u * uv[:, 1:]], 1)
    return (triangles[faces] * weights[..., None]).sum(1)


def load_partnet_raw(directory, row, category, split, *, identity_map=None,
                     samples_per_obj=256, seed=0):
    directory = Path(directory)
    annotation = directory / "result.json"
    raw = read_json(annotation)
    root = raw[0] if isinstance(raw, list) and len(raw) == 1 else raw
    nodes, parents, paths, edges = _tree(root)
    lookup = {str(node["id"]): i for i, node in enumerate(nodes)}
    points_file = directory / "point_sample/sample-points-all-pts-nor-rgba-10000.txt"
    labels_file = directory / "point_sample/sample-points-all-label-10000.txt"
    if points_file.is_file() and labels_file.is_file():
        xyz = np.loadtxt(points_file, dtype=np.float32, ndmin=2)[:, :3]
        raw_labels = np.loadtxt(labels_file, dtype=np.int64, ndmin=1)
        unknown = set(map(str, np.unique(raw_labels))) - set(lookup)
        if unknown:
            raise ValueError(f"point GT refers to absent annotation IDs: {sorted(unknown)}")
        labels = np.array([lookup[str(x)] for x in raw_labels], np.int64)
        source = str(labels_file)
        sampling = "official_point_sample"
    else:
        xyz_parts, label_parts = [], []
        rng = np.random.default_rng(seed)
        for i, node in enumerate(nodes):
            if node.get("children"):
                continue
            for obj in node.get("objs", []):
                points = _sample_mesh(directory / "objs" / f"{obj}.obj", samples_per_obj, rng)
                xyz_parts.append(points)
                label_parts.append(np.full(len(points), i, np.int64))
        if not xyz_parts:
            raise FileNotFoundError(f"PartNet requires official point_sample GT or annotated objs: {directory}")
        xyz, labels = np.concatenate(xyz_parts), np.concatenate(label_parts)
        source, sampling = str(annotation), "surface_samples_from_annotated_obj_membership"
    return _graph(dataset="PartNet", uid=f"PartNet:{row['anno_id']}", concept=category,
                  nodes=nodes, parents=parents, paths=paths, edges=edges, xyz=xyz, labels=labels,
                  split=split, physical_uid=_identity(row, identity_map or {}), source=source,
                  metadata={"annotation_file": str(annotation), "sampling": sampling,
                            "training_role": "main_structure_supervision", "official_split_row": row})


def load_structurenet(path, row, category, split, *, geometry_path=None, identity_map=None):
    path = Path(path)
    nodes, parents, paths, edges = _tree(read_json(path), "label")
    if geometry_path is None:
        geometry_path = Path(str(path).replace("_hier", "_geo")).with_suffix(".npz")
    parts = None
    if Path(geometry_path).is_file():
        with np.load(geometry_path, allow_pickle=False) as data:
            parts = data["parts"].copy()
    xyz, labels = [], []
    for i, node in enumerate(nodes):
        if node.get("children"):
            continue
        points = parts[int(node["id"])] if parts is not None else node.get("geo")
        if points is None:
            raise ValueError(f"{path}: annotated leaf {node['id']} lacks geo/parts surface points")
        points = np.asarray(points, np.float32).reshape(-1, 3)
        xyz.append(points)
        labels.append(np.full(len(points), i, np.int64))
    return _graph(dataset="StructureNet", uid=f"StructureNet:{row['anno_id']}", concept=category,
                  nodes=nodes, parents=parents, paths=paths, edges=edges,
                  xyz=np.concatenate(xyz), labels=np.concatenate(labels), split=split,
                  physical_uid=_identity(row, identity_map or {}), source=str(path),
                  metadata={"training_role": "main_structure_supervision", "official_split_row": row,
                            "annotated_boxes": {str(n['id']): n['box'] for n in nodes if 'box' in n}})


def load_tiny(root, uid, category, names, split, *, granularity="instance"):
    """Use upstream scene concatenation order and face GT; never label by vertices."""
    import trimesh
    root = Path(root)
    mesh = trimesh.load(root / "PartObjaverse-Tiny_mesh" / f"{uid}.glb", process=False,
                        maintain_order=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    semantic_file = root / "PartObjaverse-Tiny_semantic_gt" / f"{uid}.npy"
    semantic = np.load(semantic_file, allow_pickle=False).reshape(-1)
    source = semantic_file
    if granularity == "instance":
        source = root / "PartObjaverse-Tiny_instance_gt" / f"{uid}.npy"
        raw = np.load(source, allow_pickle=False).reshape(-1)
    elif granularity == "semantic":
        raw = semantic
    else:
        raise ValueError("Tiny granularity must be instance or semantic")
    if semantic.dtype.kind not in "iu" or raw.dtype.kind not in "iu":
        raise ValueError("Tiny face GT must use integer labels")
    if len(raw) != len(mesh.faces) or len(semantic) != len(raw):
        raise ValueError("Tiny GT must align exactly with upstream mesh face order")
    valid = (raw >= 0) & (semantic >= 0)
    if np.any(semantic[valid] >= len(names)):
        raise ValueError("Tiny semantic face IDs exceed the official ordered label set")
    raw_ids = np.unique(raw[valid])
    nodes = [{"id": "root", "name": category}]
    labels = np.empty(valid.sum(), np.int64)
    for index, label in enumerate(raw_ids, 1):
        sem_ids = np.unique(semantic[valid & (raw == label)])
        if len(sem_ids) != 1:
            raise ValueError("Tiny instance has conflicting semantic GT; annotation must be corrected explicitly")
        nodes.append({"id": str(int(label)), "name": names[int(sem_ids[0])]})
        labels[raw[valid] == label] = index
    return _graph(dataset="PartObjaverse-Tiny", uid=f"PartObjaverse-Tiny:{uid}", concept=category,
                  nodes=nodes, parents=[None] + [0] * len(raw_ids),
                  paths=[category] + [f"{category}/{n['name']}" for n in nodes[1:]],
                  edges=[RelationEdge(0, i, "parent", provenance="annotation") for i in range(1, len(nodes))],
                  xyz=np.asarray(mesh.triangles_center)[valid], labels=labels, split=split,
                  physical_uid=f"Objaverse:{uid}", source=str(source),
                  metadata={"training_role": "adaptation_stress_only", "semantic_source": str(semantic_file),
                            "point_source": "original_face_centroid", "source_face_ids": np.flatnonzero(valid).tolist(),
                            "ignored_unannotated_faces": int((~valid).sum()), "granularity": granularity})


def _semantics(path):
    result = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields:
            result[int(fields[0])] = fields[1]
    return result


def _h5_graphs(config, category, split, identity_map):
    import h5py
    root = Path(config["root"])
    level = int(config.get("level", 3))
    folder = root / "sem_seg_h5" / f"{category}-{level}"
    if not folder.is_dir():
        folder = root / f"{category}-{level}"
    semantic_file = config.get("semantic_files", {}).get(category)
    if semantic_file is None:
        semantic_file = root / "stats/after_merging_label_ids" / f"{category}-level-{level}.txt"
    semantics = _semantics(semantic_file)
    split_rows = {str(r["anno_id"]): r for r in _split_rows(config, category, split)}
    files = sorted(folder.glob(f"{split}-*.h5"))
    if not files:
        raise FileNotFoundError(f"no official semantic H5 files: {folder}/{split}-*.h5")
    for file in files:
        records = read_json(file.with_suffix(".json"))
        with h5py.File(file, "r") as data:
            xyzs = data["data"] if "data" in data else data["pts"]
            label_array = data["label_seg"] if "label_seg" in data else data["label"]
            if len(records) != len(xyzs):
                raise ValueError("H5 companion metadata must align with object rows")
            for row_index, record in enumerate(records):
                anno_id = str(record["anno_id"])
                if anno_id not in split_rows:
                    raise ValueError("H5 object not present in requested official split")
                row = {**record, **split_rows[anno_id]}
                raw = np.asarray(label_array[row_index], np.int64)
                # Upstream semantic label 0 denotes unlabeled background.
                keep = raw > 0
                unique = np.unique(raw[keep])
                if any(int(i) not in semantics for i in unique):
                    raise ValueError("H5 semantic IDs require matching official category-level semantics")
                nodes = [{"id": "root", "name": category}] + [{"id": str(i), "name": semantics[int(i)]} for i in unique]
                labels = np.searchsorted(unique, raw[keep]) + 1
                yield _graph(dataset="PartNet", uid=f"PartNet:{anno_id}", concept=category,
                             nodes=nodes, parents=[None] + [0] * len(unique),
                             paths=[category] + [semantics[int(i)] for i in unique],
                             edges=[RelationEdge(0, i, "parent", provenance="annotation") for i in range(1, len(nodes))],
                             xyz=np.asarray(xyzs[row_index])[keep, :3], labels=labels, split=split,
                             physical_uid=_identity(row, identity_map), source=f"{file}#row={row_index}",
                             metadata={"training_role": "semantic_adapter_only", "granularity": "semantic",
                                       "hierarchy_status": "missing_from_sem_seg_h5", "instance_status": "missing_from_sem_seg_h5",
                                       "ignored_unannotated_points": int((~keep).sum()), "official_split_row": row})


def prepare_dataset(config):
    kind = config.get("kind", "partnet").lower()
    if kind not in {"partnet", "structurenet", "tiny"}:
        raise ValueError("dataset kind must be partnet, structurenet or tiny")
    root, output = Path(config["root"]), Path(config["output"])
    if not root.is_dir():
        raise FileNotFoundError(f"authorized dataset root is missing: {root}")
    splits = config.get("splits", ["train", "val"])
    if any(split not in {"train", "val", "test"} for split in splits):
        raise ValueError("splits must use train, val or test")
    identity_map = config.get("identity_map", {})
    if isinstance(identity_map, str):
        identity_map = read_json(identity_map)
    features = config.get("point_features", {})
    if isinstance(features, str):
        index_path = Path(features)
        features = {k: str(index_path.parent / v) for k, v in read_json(index_path)["features"].items()}
    categories = config.get("categories", ["Chair", "Table"])
    tiny_meta = None
    if kind == "tiny":
        if not config.get("split_files"):
            raise ValueError("Tiny has no official train/val split; supply explicit split_files for adaptation")
        tiny_meta = read_json(root / "PartObjaverse-Tiny_semantic.json")
        categories = config.get("categories", list(tiny_meta))
    output.mkdir(parents=True, exist_ok=True)
    index, feature_index, missing_identity = [], {}, []
    seen_uid, object_splits = set(), {}
    for category in categories:
        for split in splits:
            if kind == "partnet" and config.get("format", "raw") == "sem_seg_h5":
                current = _h5_graphs(config, category, split, identity_map)
            else:
                rows = _split_rows(config, category, split)
                limit = config.get("max_objects_per_split")
                if limit is not None:
                    if int(limit) < 1:
                        raise ValueError("max_objects_per_split must be positive")
                    rows = rows[:int(limit)]
                def iter_graphs():
                    for row in rows:
                        anno_id = str(row.get("anno_id", row.get("uid", "")))
                        row = {**row, "anno_id": anno_id}
                        if kind == "partnet":
                            directory = root / "data" / anno_id
                            if not directory.is_dir():
                                directory = root / anno_id
                            graph = load_partnet_raw(directory, row, category, split, identity_map=identity_map,
                                                     samples_per_obj=int(config.get("samples_per_obj", 256)),
                                                     seed=int(config.get("seed", 0)))
                        elif kind == "structurenet":
                            hierarchy = root / f"{category.lower()}_hier"
                            if not hierarchy.is_dir():
                                hierarchy = root
                            graph = load_structurenet(hierarchy / f"{anno_id}.json", row, category, split,
                                                     identity_map=identity_map)
                        else:
                            if anno_id not in tiny_meta[category]:
                                continue
                            graph = load_tiny(root, anno_id, category, tiny_meta[category][anno_id], split,
                                              granularity=config.get("granularity", "instance"))
                        yield graph
                current = iter_graphs()
            limit = config.get("max_objects_per_split")
            for i, graph in enumerate(current):
                if limit is not None and i >= int(limit):
                    break
                if graph.uid in seen_uid:
                    raise ValueError(f"duplicate graph across dataset/splits: {graph.uid}")
                seen_uid.add(graph.uid)
                physical = graph.metadata["physical_object_uid"]
                if physical and object_splits.setdefault(physical, split) != split:
                    raise ValueError(f"physical object leaks across splits: {physical}")
                if graph.uid in features:
                    point_features = np.load(features[graph.uid], allow_pickle=False)
                    if point_features.shape != (len(graph.points), PART_DIM) or not np.isfinite(point_features).all():
                        raise ValueError(f"{graph.uid}: frozen features must align with all annotated points")
                    graph.part_features, graph.feature_valid = pool_annotated_features(graph, point_features)
                    graph.metadata["missing_fields"].remove("partfield_features")
                folder = "graph_" + hashlib.sha256(graph.uid.encode()).hexdigest()[:16]
                save_bundle(graph, output / folder)
                index.append({"uid": graph.uid, "path": folder, "split": graph.metadata["split"],
                              "physical_object_uid": physical, "concept": graph.concept})
                if not physical:
                    missing_identity.append(graph.uid)
                if graph.uid in features:
                    feature_path = output / folder / "point_features.npy"
                    np.save(feature_path, point_features)
                    feature_index[graph.uid] = str(feature_path.relative_to(output))
                if len(index) % 100 == 0:
                    write_json(output / "status.json", {"status": "preparing", "completed": len(index),
                                                        "category": category, "split": split})
                    print(f"Prepared {len(index)} annotated objects ({category}/{split})", flush=True)
    if not index:
        raise ValueError("no annotated objects selected")
    write_json(output / "index.json", {"schema_version": 1, "graphs": index})
    write_json(output / "feature_index.json", {"schema_version": 1, "features": feature_index,
                                               "missing": [r["uid"] for r in index if r["uid"] not in feature_index]})
    report = {"status": "prepared", "graphs": len(index), "output": str(output),
              "feature_ready": len(feature_index), "missing_physical_identity": missing_identity}
    write_json(output / "preparation.json", report)
    write_json(output / "status.json", report)
    return report
