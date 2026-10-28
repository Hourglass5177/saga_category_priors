"""Merge the official PartNet training root parts into complete triangle meshes.

The source solid archives remain untouched. Each category is extracted once
with an exact member list; only this command's temporary OBJ files are removed.
"""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np


CATEGORIES = {"Chair": "chair", "Table": "table"}
GIB = 1024 ** 3


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_members(archive, executable):
    """Read the small archive directory, never decompress its solid data here."""
    process = subprocess.Popen([executable, "l", "-slt", str(archive)],
                               stdout=subprocess.PIPE, text=True, encoding="utf-8")
    members, current = {}, {}
    for line in process.stdout:
        if line.startswith("Path = "):
            if current.get("path", "").endswith(".obj") and "size" in current:
                members[current["path"]] = current
            current = {"path": line[7:].strip()}
        elif line.startswith("Size = "):
            current["size"] = int(line[7:])
        elif line.startswith("Block = ") and line[8:].strip():
            current["block"] = int(line[8:])
    if current.get("path", "").endswith(".obj") and "size" in current:
        members[current["path"]] = current
    if process.wait() != 0:
        raise RuntimeError(f"Could not list archive: {archive}")
    return members


def category_plan(root, output, category, executable):
    plan_path = output / "plans" / f"{category}.json"
    if plan_path.is_file():
        plan = read_json(plan_path)
        if plan["source_root"] != str(root):
            raise ValueError("Existing plan belongs to a different PartNet source")
        return plan
    split_root = root / "stats/train_val_test_split"
    rows = read_json(split_root / f"{category}.train.json")
    held_out = {str(row["model_id"]) for split in ("val", "test")
                for row in read_json(split_root / f"{category}.{split}.json")}
    identities = [str(row["model_id"]) for row in rows]
    if len(set(identities)) != len(rows) or set(identities) & held_out:
        raise ValueError(f"PartNet {category} has duplicate or held-out physical identities")
    archive = root / "archives" / f"{category}.7z"
    members = archive_members(archive, executable)
    candidates = []
    for row in rows:
        annotation_id = str(row["anno_id"])
        if not annotation_id.isdigit():
            raise ValueError(f"Unexpected annotation ID: {annotation_id!r}")
        annotation = root / "data" / annotation_id / "result_after_merging.json"
        tree = read_json(annotation)
        if not isinstance(tree, list) or len(tree) != 1 or not tree[0].get("objs"):
            raise ValueError(f"Expected one annotated complete-object root: {annotation}")
        parts = list(dict.fromkeys(tree[0]["objs"]))
        if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in parts):
            raise ValueError(f"Unexpected part filename in {annotation}")
        names = [f"{category}/{annotation_id}/objs/{part}.obj" for part in parts]
        missing = [name for name in names if name not in members]
        if missing:
            raise FileNotFoundError(f"Root references absent archive members: {missing[:5]}")
        candidates.append(dict(
            id=f"PartNet:{annotation_id}", physical_id=f"ShapeNet:{row['model_id']}",
            class_name=CATEGORIES[category], category=category, split="train", anno_id=annotation_id,
            mesh_path=f"meshes/{category}/{annotation_id}.ply", source_annotation=str(annotation),
            source_annotation_sha256=sha256(annotation), source_archive=str(archive),
            source_parts=parts, archive_members=[members[name] for name in names],
            obj_bytes=sum(members[name]["size"] for name in names),
            last_solid_block=max(members[name]["block"] for name in names),
            local_rotation="identity", geometry_kind="complete_root_triangle_mesh",
            coordinate_units="PartNet native; metric scale unspecified"))
    plan = dict(source_root=str(root), category=category, candidate_count=len(candidates),
                selected_obj_count=sum(len(row["source_parts"]) for row in candidates),
                selected_obj_bytes=sum(row["obj_bytes"] for row in candidates),
                all_archive_obj_count=len(members),
                all_archive_obj_bytes=sum(row["size"] for row in members.values()),
                archive_bytes=archive.stat().st_size, candidates=candidates)
    write_json(plan_path, plan)
    return plan


def read_obj(path):
    """Retain every source vertex and triangle, including duplicate vertices."""
    vertices, faces = [], []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if fields[0] == "v":
                if len(fields) < 4:
                    raise ValueError(f"Invalid vertex at {path}:{line_number}")
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "f":
                if len(fields) != 4:
                    raise ValueError(f"Non-triangle source face at {path}:{line_number}")
                indices = [int(value.split("/")[0]) for value in fields[1:]]
                if 0 in indices:
                    raise ValueError(f"OBJ face has index zero at {path}:{line_number}")
                faces.append([value - 1 if value > 0 else len(vertices) + value for value in indices])
    xyz, triangles = np.asarray(vertices, dtype="<f8"), np.asarray(faces, dtype="<i4")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(f"Source part has no complete triangle geometry: {path}")
    if not np.isfinite(xyz).all() or triangles.min() < 0 or triangles.max() >= len(xyz):
        raise ValueError(f"Invalid coordinates or face indices: {path}")
    return xyz, triangles


def write_ply(path, vertices, faces):
    """Binary little-endian PLY with double vertices and all original faces."""
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment Complete PartNet root parts; no sampling or simplification\n"
              f"element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n").encode("ascii")
    encoded = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    encoded["count"] = 3
    encoded["indices"] = faces
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(header)
        vertices.astype("<f8", copy=False).tofile(stream)
        encoded.tofile(stream)
    expected = len(header) + vertices.size * 8 + len(encoded) * 13
    if temporary.stat().st_size != expected:
        raise IOError(f"Incomplete PLY: {temporary}")
    temporary.replace(path)


def reserve_space(output, reserve, extra=0):
    free = shutil.disk_usage(output).free
    if free < reserve + extra:
        raise RuntimeError(f"Need {(reserve + extra) / GIB:.2f} GiB free; have {free / GIB:.2f} GiB")
    return free


def completed_record(output, row):
    mesh = output / row["mesh_path"]
    sidecar = mesh.with_suffix(".json")
    if not mesh.is_file() or not sidecar.is_file():
        return None
    record = read_json(sidecar)
    if (record["source_annotation_sha256"] != row["source_annotation_sha256"]
            or record["mesh_bytes"] != mesh.stat().st_size):
        raise ValueError(f"Existing mesh differs from its source plan: {mesh}")
    return record


def extract_category(rows, output, executable, reserve, threads):
    if not rows:
        return None
    category = rows[0]["category"]
    scratch = output / "temporary-obj" / category
    scratch.mkdir(parents=True, exist_ok=True)
    marker = scratch / ".instance-formation-partnet-extraction.json"
    expected_marker = {"output": str(output), "category": category}
    if marker.is_file() and read_json(marker) != expected_marker:
        raise ValueError(f"Temporary extraction folder belongs to another run: {scratch}")
    write_json(marker, expected_marker)
    selected_bytes = sum(row["obj_bytes"] for row in rows)
    # ASCII coordinates/faces are larger than their binary representation in
    # practice. Four times their size also reserves conservative PLY headroom.
    reserve_space(output, reserve, extra=4 * selected_bytes + 2048 * len(rows))
    members = [member for row in rows for member in row["archive_members"]]
    for member in members:
        path = PurePosixPath(member["path"])
        if path.is_absolute() or ".." in path.parts or path.parts[0] != category:
            raise ValueError("Unexpected archive member path")
    selection = output / "plans" / f"{category}-extract.txt"
    selection.write_text("\n".join(member["path"] for member in members) + "\n", encoding="utf-8")
    log_path = output / "logs" / f"{category}-extract.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [executable, "x", "-y", "-spd", "-bd", "-bsp0", "-scsUTF-8", f"-mmt={threads}",
               f"-o{scratch}", rows[0]["source_archive"], f"-i@{selection}"]
    print(json.dumps(dict(stage="extract", category=category, objects=len(rows),
                          selected_bytes=selected_bytes, command=command)), flush=True)
    with log_path.open("ab", buffering=0) as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                reserve_space(output, reserve)
                time.sleep(10)
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if process.returncode:
        raise RuntimeError(f"7z extraction failed ({process.returncode}); see {log_path}")
    for member in members:
        path = scratch / member["path"]
        if path.stat().st_size != member["size"]:
            raise IOError(f"Incomplete extracted source part: {path}")
    return scratch


def merge_object(row, scratch, output, reserve):
    reserve_space(output, reserve, extra=3 * row["obj_bytes"] + 2048)
    vertices, faces, parts = [], [], []
    offset = 0
    for member in row["archive_members"]:
        xyz, triangles = read_obj(scratch / member["path"])
        vertices.append(xyz)
        faces.append(triangles + offset)
        parts.append(dict(source=member["path"], first_vertex=offset,
                          vertex_count=len(xyz), face_count=len(triangles)))
        offset += len(xyz)
    vertices, faces = np.concatenate(vertices), np.concatenate(faces)
    mesh = output / row["mesh_path"]
    write_ply(mesh, vertices, faces)
    record = {key: value for key, value in row.items() if key != "archive_members"}
    record.update(vertex_count=len(vertices), face_count=len(faces), parts=parts,
                  bounds=[vertices.min(0).tolist(), vertices.max(0).tolist()],
                  mesh_bytes=mesh.stat().st_size, mesh_sha256=sha256(mesh),
                  vertex_storage="float64", face_storage="int32 triangles", sampled=False)
    write_json(mesh.with_suffix(".json"), record)
    # Remove exactly the extracted files listed for this completed object.
    for member in row["archive_members"]:
        path = scratch / member["path"]
        if not path.resolve().is_relative_to(scratch.resolve()):
            raise ValueError("Refusing to remove a file outside our extraction directory")
        path.unlink()
    return record


def write_manifest(output, plans, class_names):
    rows = [row for plan in plans for row in plan["candidates"]]
    ready = [record for row in rows if (record := completed_record(output, row)) is not None]
    covered = sorted({record["class_name"] for record in ready})
    manifest = dict(class_names=class_names, candidates=ready, split="train",
                    complete=len(ready) == len(rows), expected_candidate_count=len(rows),
                    purpose="full_training_bank_input", training_eligible=len(ready) == len(rows),
                    geometry_kind="complete_root_triangle_mesh", covered_classes=covered,
                    classes_without_cad=[name for name in class_names if name not in covered])
    write_json(output / "train-candidates.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "probe", "full"))
    parser.add_argument("--partnet-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", choices=tuple(CATEGORIES), default=list(CATEGORIES))
    parser.add_argument("--taxonomy", type=Path,
                        default=Path(__file__).resolve().parents[2] / "category_priors/joint_instance/scannet200.json")
    parser.add_argument("--reserve-gib", type=float, default=128)
    parser.add_argument("--extract-threads", type=int, default=2)
    args = parser.parse_args()
    if args.reserve_gib < 128 or args.extract_threads < 1:
        parser.error("Reserve at least 128 GiB and use at least one extraction thread")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root, output = args.partnet_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if output.is_relative_to(root) or root.is_relative_to(output):
        parser.error("Output and source dataset must be separate directories")
    executable = shutil.which("7z")
    if executable is None:
        parser.error("7z is required to read the existing solid archives")
    reserve = int(args.reserve_gib * GIB)
    plans = [category_plan(root, output, name, executable) for name in args.categories]
    inventory = dict(source_root=str(root), output=str(output), free_bytes=reserve_space(output, reserve),
                     reserved_bytes=reserve,
                     categories=[{key: value for key, value in plan.items() if key != "candidates"} for plan in plans])
    write_json(output / "inventory.json", inventory)
    print(json.dumps(inventory), flush=True)
    if args.stage == "inventory":
        return
    summary = []
    for plan in plans:
        rows = plan["candidates"]
        if args.stage == "probe":
            # One complete real object per category, in the earliest available
            # solid block, so the preliminary read does not scan each archive.
            rows = [min(rows, key=lambda row: (row["last_solid_block"], row["obj_bytes"]))]
        pending = [row for row in rows if completed_record(output, row) is None]
        scratch = extract_category(pending, output, executable, reserve, args.extract_threads)
        for index, row in enumerate(pending, 1):
            record = merge_object(row, scratch, output, reserve)
            if index == 1 or index % 100 == 0 or index == len(pending):
                print(json.dumps(dict(stage="merge", category=plan["category"], completed=index,
                                      total=len(pending), id=row["id"], vertices=record["vertex_count"],
                                      faces=record["face_count"], free_bytes=shutil.disk_usage(output).free)), flush=True)
        summary.extend(completed_record(output, row) for row in rows)
        write_manifest(output, plans, read_json(args.taxonomy)["class_names"])
    if args.stage == "probe":
        write_json(output / "probe-summary.json", summary)
        write_json(output / "probe-candidates.json", dict(
            class_names=read_json(args.taxonomy)["class_names"], candidates=summary,
            complete=True, expected_candidate_count=len(summary), split="train",
            geometry_kind="complete_root_triangle_mesh", purpose="runtime_check_only",
            training_eligible=False))
    print(json.dumps(dict(stage=args.stage, complete=True, objects=len(summary),
                          manifest=str(output / "train-candidates.json"))), flush=True)


if __name__ == "__main__":
    main()
