"""Continue the authorized two-scene ScanNet++ pilot under the original ledger.

Reconstruct and extract common RGB evidence serially. Stop for target/capacity
adaptation rather than silently applying ScanNet200 labels or truncating objects.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from server_continue import RUNTIME, LAUNCH, attempts, write

WORK = Path("/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017")
PREPARED = Path("/mnt/data/3dgs-research/scannetpp")
SCENES = ("00777c41d4", "00a231a370")
PREFIX = "joint-instance-scannetpp-20261017-"
BASELINE = ["/bin/bash", "/saga-runtime/entrypoint.sh", "baseline",
            "/root/autodl-tmp/saga/conda/envs/saga/bin/python", LAUNCH]


def status(stage, **extra):
    record = dict(stage=stage, pid=os.getpid(), updated_at=time.time(), **extra)
    write(WORK / "status.json", record)
    print(json.dumps(record), flush=True)


def runtime(arguments, name):
    with (WORK / (name + ".log")).open("ab") as log:
        result = subprocess.run([str(RUNTIME), "dev2", "--scannetpp-shared", *arguments],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}; inspect logs before recovery")


def gpu(job, name):
    previous = [a for a in attempts() if a["task_id"] == job["id"]]
    if previous:
        if previous[-1]["status"] == "complete":
            return
        raise RuntimeError(f"{name} has a previous unfinished/failed attempt; inspect before recovery")
    while True:
        active = [a for a in attempts() if a["status"] == "running"]
        free = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                           "--format=csv,noheader,nounits"], text=True).strip())
        if not active and free >= 12288 and shutil.disk_usage(WORK).free >= 15 * 1024**3:
            break
        status("waiting_for_resources", next_stage=name, active_tasks=[a["task_id"] for a in active],
               free_gpu_mib=free)
        time.sleep(30)
    path = WORK / (name + "-job.json")
    write(path, job)
    os.chown(path, 1000, 1000)
    status(name)
    runtime(["--gpu", "--ledger-write", LAUNCH, "supervised.py", "--job", str(path)], name)


def scene_root(sid):
    source = PREPARED / sid
    manifest = json.loads((source / "scene_preparation_manifest.json").read_text())
    if manifest["kind"] != "scannetpp_shared_training_scene" or manifest["scene_id"] != sid:
        raise ValueError("Wrong prepared scene")
    if sid not in Path(manifest["official_train_list"]).read_text().split():
        raise ValueError("Scene is not in the official training split")
    target = WORK / "scenes" / sid
    target.mkdir(parents=True, exist_ok=True)
    os.chown(target, 1000, 1000)
    for name in ("fastRecon", "scene_preparation_manifest.json"):
        link = target / name
        if link.is_symlink() or link.exists():
            if link.resolve() != (source / name).resolve():
                raise ValueError("Existing scene link differs")
        else:
            link.symlink_to(source / name)
    return target, manifest


def plans():
    result = []
    for sid in SCENES:
        root, manifest = scene_root(sid)
        sparse = root / "fastRecon/dense/sparse/0"
        required = [root / "scene_preparation_manifest.json", sparse / "points3D.ply",
                    sparse / "cameras.txt", sparse / "images.txt"]
        required += [sparse / "images" / row["filename"] for row in manifest["frame_selection"]["frames"]]
        if any(not p.is_file() for p in required):
            raise FileNotFoundError("Prepared shared input is unavailable")
        job = dict(id=PREFIX + "reconstruct-" + sid,
            argv=[*BASELINE, "reconstruct_scannetpp", "--source_path", str(root),
                  "--model_path", str(root / "output_models"), "--images_path", str(sparse / "images"),
                  "--sparse_path", str(sparse), "--point_cloud_path", str(sparse / "points3D.ply"),
                  "--sh_degree", "0", "--iterations", "30000", "--resolution", "1",
                  "--allow_principle_point_shift", "--save_iterations", "15000", "30000",
                  "--checkpoint_iterations", "5000", "10000", "15000", "20000", "25000", "30000"],
            cwd="/root/autodl-tmp/saga/workspace/saga", training_scenes=[sid],
            purpose="Authorized ScanNet++ pilot reconstruction from shared RGB, cameras and unlabeled geometry; 9 GiB allocation cap",
            required_inputs=[str(p) for p in required])
        result.append((sid, root, job))
    return result


def main(prepare_only=False):
    WORK.mkdir(parents=True, exist_ok=True)
    os.chown(WORK, 1000, 1000)
    with (WORK / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            prepared = plans()
            if prepare_only:
                for sid, _, job in prepared:
                    write(WORK / ("reconstruct-" + sid + "-job.json"), job)
                print(json.dumps(dict(stage="plans_prepared", scenes=list(SCENES))), flush=True)
                return
            for sid, root, job in prepared:
                gpu(job, "reconstruct-" + sid)
                model = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
                if not model.is_file() or model.stat().st_size < 1024:
                    raise RuntimeError(f"Missing completed reconstruction: {sid}")
                status("select_images", scene_id=sid)
                runtime([LAUNCH, "prepare_evidence_images.py", "--scene-root", str(root),
                         "--output", str(WORK / "evidence" / sid)], "select-images-" + sid)
            evidence = [WORK / "evidence" / sid for sid in SCENES]
            gpu(dict(id=PREFIX + "image-evidence", argv=[*BASELINE, "extract_image_evidence.py",
                     "--evidence-roots", *map(str, evidence), "--memory-gib", "9"],
                     cwd="/saga-runtime/joint-instance", training_scenes=list(SCENES),
                     purpose="Frozen DINOv2 and SAM observations from real RGB; no plane or instance labels used",
                     required_inputs=[str(p / "selected-views.json") for p in evidence]), "image-evidence")
            status("ready_for_targets", completed=["two_reconstructions", "shared_image_evidence"],
                   next="Validate reconstruction, adapt ScanNet++ aligned coordinates, 84-class and ambiguous instance targets, then measure full-object capacity before learning")
        except BaseException as error:
            status("needs_attention", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    main(parser.parse_args().prepare_only)
