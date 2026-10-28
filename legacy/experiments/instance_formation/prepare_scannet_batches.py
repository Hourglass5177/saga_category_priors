"""Run bounded ScanNet download/export batches while retaining complete raw files."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import socket
import time

import scannet_pipeline as pipeline


GIB = 1024 ** 3


def physical_first(scenes):
    first = {}
    for scene in sorted(scenes):
        first.setdefault(pipeline._physical(scene), scene)
    ordered_physical = list(dict.fromkeys(pipeline._physical(s) for s in scenes))
    primary = [first[s] for s in ordered_physical]
    selected = set(primary)
    return primary + [s for s in scenes if s not in selected]


def make_batches(train_plan, development_plan, sizes, archive_root, active_root,
                 *, archive_budget=600 * GIB, batch_budget=12 * GIB):
    plans = {p["split"]: p for p in (train_plan, development_plan)}
    if set(plans) != {"train", "development"}:
        raise ValueError("Expected separate train and development plans")
    files = {(r["scene_id"], r["suffix"]): r for r in sizes["files"]}
    scenes = {role: physical_first([r["scene_id"] for r in plan["scenes"]])
              for role, plan in plans.items()}
    # Cover distinct training rooms early; include development rooms regularly.
    order = []
    while any(scenes.values()):
        for role, count in (("train", 16), ("development", 2)):
            order += [(role, scene) for scene in scenes[role][:count]]
            scenes[role] = scenes[role][count:]
    archive_allocated = 0
    batches = []
    for role, scene in order:
        sensor = files[(scene, ".sens")]
        labels = files[(scene, pipeline.INSTANCE_SUFFIX)]
        if sensor.get("bytes", 0) <= 0 or labels.get("bytes", 0) <= 0:
            raise ValueError(f"Unmeasured official files: {scene}")
        # The external exFAT volume allocates in 1 MiB clusters.
        allocated = ((sensor["bytes"] + 1024 ** 2 - 1) // (1024 ** 2)) * 1024 ** 2
        target = archive_root if archive_allocated + allocated <= archive_budget else active_root
        if target == archive_root:
            archive_allocated += allocated
        combined = sensor["bytes"] + labels["bytes"]
        if (not batches or batches[-1]["split"] != role or batches[-1]["sens_root"] != str(target)
                or batches[-1]["download_bytes"] + combined > batch_budget):
            batches.append(dict(split=role, sens_root=str(target), scene_ids=[], download_bytes=0))
        batches[-1]["scene_ids"].append(scene)
        batches[-1]["download_bytes"] += combined
    return dict(schema_version=1, archive_root=str(archive_root), active_root=str(active_root),
                archive_budget_bytes=archive_budget, archive_allocated_bytes=archive_allocated,
                required_scans=len(order), full_sensor_files_retained=True,
                plans=plans, sizes=files_to_json(files), batches=batches)


def files_to_json(files):
    return {scene + suffix: value["bytes"] for (scene, suffix), value in files.items()}


def make_evaluation_batches(plan, sizes, archive_root, active_root,
                            *, archive_budget=90 * GIB, batch_budget=12 * GIB):
    if plan["split"] != "evaluation":
        raise ValueError("Expected an evaluation plan")
    files = {(r["scene_id"], r["suffix"]): r for r in sizes["files"]}
    # Existing RGB-D and Gaussians make the first evaluation scenes available early.
    rows = sorted(plan["scenes"], key=lambda r: (r["sens"] is None, not r["gaussian_ready"], r["scene_id"]))
    allocated = 0
    batches = []
    for row in rows:
        scene = row["scene_id"]
        raw = files[(scene, ".sens")]["bytes"]
        labels = files[(scene, pipeline.INSTANCE_SUFFIX)]["bytes"]
        if min(raw, labels) <= 0:
            raise ValueError(f"Unmeasured official files: {scene}")
        missing_raw = 0 if row["sens"] else raw
        missing_labels = 0 if row["instance_archive"] else labels
        needed = ((missing_raw + 1024 ** 2 - 1) // (1024 ** 2)) * 1024 ** 2
        target = archive_root if needed and allocated + needed <= archive_budget else active_root
        if target == archive_root:
            allocated += needed
        total = missing_raw + missing_labels
        if (not batches or batches[-1]["sens_root"] != str(target)
                or batches[-1]["download_bytes"] + total > batch_budget
                or len(batches[-1]["scene_ids"]) >= 16):
            batches.append(dict(split="evaluation", sens_root=str(target), scene_ids=[], download_bytes=0))
        batches[-1]["scene_ids"].append(scene)
        batches[-1]["download_bytes"] += total
    return dict(schema_version=1, archive_root=str(archive_root), active_root=str(active_root),
                archive_budget_bytes=archive_budget, archive_allocated_bytes=allocated,
                required_scans=len(rows), full_sensor_files_retained=True,
                plans={"evaluation": plan}, sizes=files_to_json(files), batches=batches)


def _ready(manifest, plan, row, stride):
    if not manifest.is_file():
        return False
    meta = json.loads(manifest.read_text())
    return (meta.get("splits_sha256") == plan["splits_sha256"]
            and meta.get("split") == plan["split"]
            and meta.get("source_sens") == row["sens"]
            and meta.get("frame_stride", 20) == stride and meta.get("max_frames") is None
            and bool(meta.get("frames"))
            and all((manifest.parent / frame[k]).is_file()
                    for frame in meta["frames"] for k in ("image", "depth")))


def run(queue_path, official_script, output, *, frame_stride=20,
        active_reserve=128 * GIB, archive_reserve=64 * GIB):
    queue_path, output = Path(queue_path), Path(output)
    queue = json.loads(queue_path.read_text())
    import fcntl
    lock = queue_path.with_suffix(".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    socket.setdefaulttimeout(120)
    status_path = queue_path.with_name(queue_path.stem + "-status.json")
    status = json.loads(status_path.read_text()) if status_path.exists() else dict(completed_batches=[])
    status.update(state="running", pid=os.getpid(), updated=time.time())
    pipeline._save(status_path, status)
    try:
        for index, batch in enumerate(queue["batches"]):
            plan = deepcopy(queue["plans"][batch["split"]])
            plan["paths"]["sens_download_root"] = batch["sens_root"]
            plan["paths"]["sens_roots"] += [str(Path(queue[k]) / "scans")
                                              for k in ("archive_root", "active_root")]
            rows = [pipeline.locate_scene(scene, plan["paths"]) for scene in batch["scene_ids"]]
            expected = queue["sizes"]
            missing_raw = sum(expected[r["scene_id"] + ".sens"] for r in rows if r["sens"] is None)
            missing_labels = sum(expected[r["scene_id"] + pipeline.INSTANCE_SUFFIX]
                                 for r in rows if r["instance_archive"] is None)
            sens_root = Path(batch["sens_root"])
            label_root = Path(plan["paths"]["download_root"])
            sens_root.mkdir(parents=True, exist_ok=True)
            label_root.mkdir(parents=True, exist_ok=True)
            raw_on_archive = sens_root == Path(queue["archive_root"])
            for root, required, reserve in (
                    (sens_root, missing_raw, archive_reserve if raw_on_archive else active_reserve),
                    (label_root, missing_labels + (0 if raw_on_archive else missing_raw), active_reserve)):
                if shutil.disk_usage(root).free < required + reserve:
                    raise OSError(f"Insufficient reserved space at {root}: need {required + reserve} bytes")
            status.update(current_batch=index, current_split=batch["split"],
                          current_scenes=batch["scene_ids"], stage="download", updated=time.time())
            pipeline._save(status_path, status)
            print(json.dumps(dict(event="batch_started", batch=index, **batch)), flush=True)
            for scene in batch["scene_ids"]:
                status.update(current_scene=scene, stage="download", updated=time.time())
                pipeline._save(status_path, status)
                for attempt in range(3):
                    try:
                        plan = pipeline.download(plan, official_script, [scene])
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(15 * (attempt + 1))
                row = pipeline.locate_scene(scene, plan["paths"])
                for key, suffix in (("sens", ".sens"), ("instance_archive", pipeline.INSTANCE_SUFFIX)):
                    if Path(row[key]).stat().st_size != expected[row["scene_id"] + suffix]:
                        raise ValueError(f"File length differs from official source: {row[key]}")
                status.update(stage="prepare", updated=time.time())
                pipeline._save(status_path, status)
                if not _ready(output / scene / "scene.json", plan, row, frame_stride):
                    pipeline.prepare(plan, output, [scene], frame_stride)
                completed = status.setdefault("completed_scenes", [])
                if scene not in completed:
                    completed.append(scene)
                status.update(updated=time.time())
                pipeline._save(status_path, status)
                print(json.dumps(dict(event="scene_complete", scene_id=scene, split=batch["split"])), flush=True)
            if index not in status["completed_batches"]:
                status["completed_batches"].append(index)
            status.update(updated=time.time())
            pipeline._save(status_path, status)
            print(json.dumps(dict(event="batch_complete", batch=index, scenes=batch["scene_ids"])), flush=True)
        status.update(state="complete", stage="complete", updated=time.time())
        pipeline._save(status_path, status)
    except BaseException as error:
        status.update(state="failed", error=repr(error), updated=time.time())
        pipeline._save(status_path, status)
        raise
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--train-plan", type=Path, required=True)
    plan.add_argument("--development-plan", type=Path, required=True)
    plan.add_argument("--sizes", type=Path, required=True)
    plan.add_argument("--archive-root", type=Path, required=True)
    plan.add_argument("--active-root", type=Path, required=True)
    plan.add_argument("--archive-budget-gib", type=int, default=600)
    plan.add_argument("--batch-budget-gib", type=int, default=12)
    plan.add_argument("--output", type=Path, required=True)
    evaluation = sub.add_parser("evaluation-plan")
    evaluation.add_argument("--plan", type=Path, required=True)
    evaluation.add_argument("--sizes", type=Path, required=True)
    evaluation.add_argument("--archive-root", type=Path, required=True)
    evaluation.add_argument("--active-root", type=Path, required=True)
    evaluation.add_argument("--archive-budget-gib", type=int, default=90)
    evaluation.add_argument("--batch-budget-gib", type=int, default=12)
    evaluation.add_argument("--output", type=Path, required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--queue", type=Path, required=True)
    execute.add_argument("--official-script", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--frame-stride", type=int, default=20)
    args = parser.parse_args()
    if args.command in ("plan", "evaluation-plan"):
        read = lambda p: json.loads(p.read_text())
        if args.command == "plan":
            result = make_batches(read(args.train_plan), read(args.development_plan), read(args.sizes),
                                  args.archive_root, args.active_root,
                                  archive_budget=args.archive_budget_gib * GIB,
                                  batch_budget=args.batch_budget_gib * GIB)
        else:
            result = make_evaluation_batches(read(args.plan), read(args.sizes), args.archive_root,
                                             args.active_root, archive_budget=args.archive_budget_gib * GIB,
                                             batch_budget=args.batch_budget_gib * GIB)
        pipeline._save(args.output, result)
        print(json.dumps(dict(scans=result["required_scans"], batches=len(result["batches"]),
                              archive_allocated_bytes=result["archive_allocated_bytes"])))
    else:
        run(args.queue, args.official_script, args.output, frame_stride=args.frame_stride)


if __name__ == "__main__":
    main()
