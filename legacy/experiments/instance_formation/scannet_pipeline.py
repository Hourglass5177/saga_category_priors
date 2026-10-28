"""Inventory, fetch and prepare ScanNet data using the project's existing readers.

Raw files may live in several legacy roots. The plan records the actual source
for every scan; downloads fill only missing .sens and filtered instance archives.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import struct
import sys
import zipfile


SCENE_PATTERN = re.compile(r"scene\d{4}_\d{2}\Z")
MESH_SUFFIXES = ("_vh_clean_2.ply", ".aggregation.json",
                 "_vh_clean_2.0.010000.segs.json", ".txt")
INSTANCE_SUFFIX = "_2d-instance-filt.zip"


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _physical(scene):
    if not SCENE_PATTERN.fullmatch(scene):
        raise ValueError(f"Invalid ScanNet scene ID: {scene}")
    return scene.rsplit("_", 1)[0]


def validate_splits(splits):
    for role in ("train", "development", "evaluation", "final_train"):
        values = splits[role]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate scans in {role}")
        for scene in values:
            _physical(scene)
    sets = {k: {_physical(s) for s in splits[k]}
            for k in ("train", "development", "evaluation")}
    for left, right in (("train", "development"), ("train", "evaluation"),
                        ("development", "evaluation")):
        if sets[left] & sets[right]:
            raise ValueError(f"Physical-scene leakage: {left}/{right}")
    if set(splits["final_train"]) != set(splits["train"]) | set(splits["development"]):
        raise ValueError("final_train must be the union of train and development")


def _existing(candidates):
    return next((str(p.absolute()) for p in candidates
                 if p.is_file() and p.stat().st_size > 0), None)


def locate_scene(scene, paths):
    mesh = Path(paths["scans_root"]) / scene
    raw_roots = [Path(p) for p in paths["sens_roots"]]
    annotation_roots = [Path(p) for p in paths["annotation_roots"]]
    target = Path(paths["download_root"]) / "scans" / scene
    raw_roots.append(target.parent)
    if paths.get("sens_download_root"):
        raw_roots.append(Path(paths["sens_download_root"]) / "scans")
    annotation_roots.append(target.parent)
    sens = _existing(p for root in raw_roots
                     for p in (root / f"{scene}.sens", root / scene / f"{scene}.sens"))
    instance = _existing(p for root in annotation_roots
                         for p in (root / scene / (scene + INSTANCE_SUFFIX),
                                   root / (scene + INSTANCE_SUFFIX)))
    gaussian = _existing(Path(root) / scene /
                        "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
                        for root in paths["reconstruction_roots"])
    missing_mesh = [suffix for suffix in MESH_SUFFIXES
                    if not (mesh / (scene + suffix)).is_file()]
    return dict(scene_id=scene, physical_scene_id=_physical(scene),
                mesh_root=str(mesh.absolute()), sens=sens, instance_archive=instance,
                gaussian_ply=gaussian, missing_mesh=missing_mesh,
                missing_downloads=([".sens"] if sens is None else []) +
                                  ([INSTANCE_SUFFIX] if instance is None else []),
                rgbd_ready=sens is not None and instance is not None and not missing_mesh,
                gaussian_ready=gaussian is not None)


def make_plan(splits_path, split, paths, scene_ids=None):
    splits_path = Path(splits_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    validate_splits(splits)
    scenes = splits[split] if scene_ids is None else scene_ids
    if len(scenes) != len(set(scenes)) or not set(scenes) <= set(splits[split]):
        raise ValueError("Requested scans must be unique members of the selected split")
    rows = [locate_scene(scene, paths) for scene in scenes]
    roles = {s: role for role in ("train", "development", "evaluation") for s in splits[role]}
    for row in rows:
        row["development_role"] = roles[row["scene_id"]]
    return dict(schema_version=1, split=split,
                splits_file=str(splits_path.absolute()),
                splits_sha256=hashlib.sha256(splits_path.read_bytes()).hexdigest(),
                paths=paths, scenes=rows, summary=summarize(rows))


def summarize(rows):
    return dict(scans=len(rows), physical_scenes=len({r["physical_scene_id"] for r in rows}),
                mesh_complete=sum(not r["missing_mesh"] for r in rows),
                sens_available=sum(r["sens"] is not None for r in rows),
                annotations_available=sum(r["instance_archive"] is not None for r in rows),
                rgbd_ready=sum(r["rgbd_ready"] for r in rows),
                gaussian_available=sum(r["gaussian_ready"] for r in rows),
                missing_downloads=dict(Counter(s for r in rows for s in r["missing_downloads"])))


def _selected_rows(plan, scene_ids):
    requested = {r["scene_id"] for r in plan["scenes"]} if scene_ids is None else set(scene_ids)
    rows = [r for r in plan["scenes"] if r["scene_id"] in requested]
    if len(rows) != len(requested):
        raise ValueError("Selected scans are absent from this plan")
    current = Path(plan["splits_file"]).read_bytes()
    if hashlib.sha256(current).hexdigest() != plan["splits_sha256"]:
        raise ValueError("Split file changed after this plan was created")
    splits = json.loads(current)
    validate_splits(splits)
    if not requested <= set(splits[plan["split"]]):
        raise ValueError("Plan scans no longer belong to the selected split")
    return rows


def check_sens(path):
    """Check the actual binary header without decoding every RGB-D frame."""
    with Path(path).open("rb") as stream:
        version, = struct.unpack("<I", stream.read(4))
        length, = struct.unpack("<Q", stream.read(8))
        if version != 4 or length > 4096:
            raise ValueError(f"Invalid ScanNet .sens header: {path}")
        stream.seek(length + 4 * 16 * 4, 1)
        color, depth, width, height, dw, dh, shift, frames = struct.unpack("<2i4IfQ", stream.read(36))
        if color not in (1, 2) or depth not in (0, 1) or min(width, height, dw, dh, shift, frames) <= 0:
            raise ValueError(f"Unsupported RGB-D header: {path}")
    return dict(frames=frames, rgb_size=[width, height], depth_size=[dw, dh],
                depth_shift=shift, bytes=Path(path).stat().st_size)


def check_annotations(path):
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt annotation member: {path}: {bad}")
        frames = {int(Path(n).stem) for n in archive.namelist() if n.endswith(".png")}
        if not frames:
            raise ValueError(f"Empty annotation archive: {path}")
    return frames


def download(plan, official_script, scene_ids=None):
    """Reuse the already supplied ScanNet downloader; do not replace its protocol."""
    rows = _selected_rows(plan, scene_ids)
    script = Path(official_script)
    spec = importlib.util.spec_from_file_location("project_scannet_downloader", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BASE_URL = "https://kaldir.vc.in.tum.de/scannet/"
    for old_row in rows:
        row = locate_scene(old_row["scene_id"], plan["paths"])
        for suffix in row["missing_downloads"]:
            root = (plan["paths"].get("sens_download_root", plan["paths"]["download_root"])
                    if suffix == ".sens" else plan["paths"]["download_root"])
            target = Path(root) / "scans" / row["scene_id"]
            module.download_scan(row["scene_id"], str(target), [suffix], True)
            path = target / (row["scene_id"] + suffix)
            check_sens(path) if suffix == ".sens" else check_annotations(path)
        print(json.dumps(dict(scene_id=row["scene_id"], downloaded=row["missing_downloads"])), flush=True)
    refreshed = {r["scene_id"] for r in rows}
    result = dict(plan)
    result["scenes"] = [dict(locate_scene(r["scene_id"], plan["paths"]),
                             development_role=r["development_role"])
                        if r["scene_id"] in refreshed else r for r in plan["scenes"]]
    result["summary"] = summarize(result["scenes"])
    result["downloader"] = dict(path=str(script.absolute()),
                                sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                                base_url=module.BASE_URL, sens_release="v1", labels_release="v2")
    return result


def prepare(plan, output, scene_ids=None, frame_stride=20, max_frames=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from category_priors.instance_formation.data import prepare_rgbd_scene
    from category_priors.scannet import read_axis_alignment

    rows = [dict(locate_scene(r["scene_id"], plan["paths"]), development_role=r["development_role"])
            for r in _selected_rows(plan, scene_ids)]
    unready = [r["scene_id"] for r in rows if not r["rgbd_ready"]]
    if unready:
        raise ValueError(f"Missing source files: {unready}")
    label_map = Path(plan["paths"]["label_map"])
    if not label_map.is_file():
        raise FileNotFoundError(label_map)
    output = Path(output)
    manifests = []
    for row in rows:
        scene = row["scene_id"]
        header = check_sens(row["sens"])
        annotated = check_annotations(row["instance_archive"])
        scan = Path(row["mesh_root"])
        manifest = prepare_rgbd_scene(
            row["sens"], output / scene, scene_id=scene,
            aggregation_path=scan / (scene + ".aggregation.json"), label_map_path=label_map,
            instance_archive=row["instance_archive"], axis_alignment=read_axis_alignment(scan / (scene + ".txt")),
            frame_stride=frame_stride, max_frames=max_frames, gaussian_ply=row["gaussian_ply"])
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if not meta["frames"] or any(f["frame_index"] not in annotated for f in meta["frames"]):
            raise ValueError(f"Prepared RGB-D frames do not match official annotations: {scene}")
        meta.update(split=plan["split"], development_role=row["development_role"],
                    splits_sha256=plan["splits_sha256"], source_sens=row["sens"], source_header=header,
                    frame_stride=frame_stride, max_frames=max_frames)
        _save(manifest, meta)
        manifests.append(str(manifest.absolute()))
        print(json.dumps(dict(scene_id=scene, frames=len(meta["frames"]), manifest=str(manifest))), flush=True)
    # Later preparation batches must retain earlier scenes from this split.
    accumulated = []
    for row in plan["scenes"]:
        path = output / row["scene_id"] / "scene.json"
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("split") == plan["split"] and existing.get("splits_sha256") == plan["splits_sha256"]:
                accumulated.append(str(path.absolute()))
    _save(output / (plan["split"] + "-scenes.json"), accumulated)
    return manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--splits", type=Path, required=True)
    audit.add_argument("--split", choices=("train", "development", "evaluation", "final_train"), default="final_train")
    audit.add_argument("--scans-root", type=Path, required=True)
    audit.add_argument("--sens-roots", type=Path, nargs="+", required=True)
    audit.add_argument("--annotation-roots", type=Path, nargs="+", required=True)
    audit.add_argument("--reconstruction-roots", type=Path, nargs="+", default=[])
    audit.add_argument("--download-root", type=Path, required=True)
    audit.add_argument("--sens-download-root", type=Path,
                       help="Optional separate destination for complete sensor files")
    audit.add_argument("--label-map", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--scene-ids", nargs="+")
    fetch = commands.add_parser("download")
    fetch.add_argument("--plan", type=Path, required=True)
    fetch.add_argument("--official-script", type=Path, required=True)
    fetch.add_argument("--scene-ids", nargs="+")
    prep = commands.add_parser("prepare")
    prep.add_argument("--plan", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--scene-ids", nargs="+")
    prep.add_argument("--frame-stride", type=int, default=20)
    prep.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.command == "audit":
        paths = {k: [str(p.absolute()) for p in getattr(args, k)] for k in
                 ("sens_roots", "annotation_roots", "reconstruction_roots")}
        paths.update({k: str(getattr(args, k).absolute()) for k in
                      ("scans_root", "download_root", "label_map")})
        if args.sens_download_root:
            paths["sens_download_root"] = str(args.sens_download_root.absolute())
        plan = make_plan(args.splits, args.split, paths, args.scene_ids)
        _save(args.output, plan)
        print(json.dumps(plan["summary"], indent=2))
    else:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        if args.command == "download":
            _save(args.plan, download(plan, args.official_script, args.scene_ids))
        else:
            prepare(plan, args.output, args.scene_ids, args.frame_stride, args.max_frames)


if __name__ == "__main__":
    main()
