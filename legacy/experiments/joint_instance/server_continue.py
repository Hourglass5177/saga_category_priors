"""Detached server continuation of data preparation and paired training.

Run as the authorized server administrator. Every GPU stage still uses the
original supervisor and usage ledger without time cutoffs. No credentials are stored here.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HOST = Path("/home/hust/3dgs-research")
OUTPUT = HOST / "validation/joint-instance"
RUNTIME = HOST / "runtime/saga-run"
LAUNCH = "/saga-runtime/joint-instance/experiments/joint_instance/launch.py"
CONTAINER_OUTPUT = Path("/saga-validation/joint-instance")
LEDGER = HOST / "cloud-root/autodl-tmp/saga/artifacts/dev2-object-scope-v2-20260909/study-ledger.jsonl"
DEV2_PYTHON = "/root/autodl-tmp/saga/venvs/dev2-object-scope-v2-20260909/bin/python"


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def status(stage, **values):
    record = dict(stage=stage, updated_at=time.time(), pid=os.getpid(), **values)
    write(OUTPUT / "server-status.json", record)
    print(json.dumps(record), flush=True)


def attempts():
    rows = [json.loads(line) for line in LEDGER.read_text().splitlines()]
    records = {}
    for row in rows:
        data = row["data"]
        if row["event"] == "start_attempt":
            records[data["lease_id"]] = dict(data, status="running", started_at=row["at"])
        elif row["event"] == "finish_attempt":
            records[data["lease_id"]].update(data)
    return list(records.values())


def wait_for_existing():
    active = [a for a in attempts() if a["status"] == "running"]
    if active:
        status("waiting_for_existing_supervised_job", tasks=[a["task_id"] for a in active])
    while active:
        time.sleep(30)
        active = [a for a in attempts() if a["status"] == "running"]


def run_runtime(arguments, name):
    status(name)
    with (OUTPUT / ("server-" + name + ".log")).open("ab") as stream:
        result = subprocess.run([str(RUNTIME), "dev2", *arguments], stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}; inspect its saved log before retrying")


def gpu(job, name):
    wait_for_existing()
    path = OUTPUT / ("server-" + name + "-job.json")
    write(path, job)
    # Host-created plans must remain writable by the existing uid-1000 runtime.
    os.chown(path, 1000, 1000)
    run_runtime(["--gpu", "--ledger-write", LAUNCH, "supervised.py", "--job",
                 str(CONTAINER_OUTPUT / path.name)], name)


def gpu_once(job, name):
    previous = [a for a in attempts() if a["task_id"] == job["id"]]
    if previous and previous[-1]["status"] == "complete":
        return
    continuations = [a for a in attempts() if a["task_id"].startswith(job["id"] + "-continuation-")]
    if continuations and continuations[-1]["status"] == "complete":
        return
    if previous:
        if any(a["status"] == "running" for a in attempts()):
            raise RuntimeError("A recorded worker is still active; do not duplicate it")
        base = job["id"]
        recovered = [a for a in attempts() if a["task_id"].startswith(base + "-recovery-")]
        if recovered and recovered[-1]["status"] == "complete":
            return
        maintenance_path = OUTPUT / "performance-resume.json"
        maintenance = json.loads(maintenance_path.read_text()) if maintenance_path.is_file() else {}
        planned = (maintenance.get("stage") == "resume_ready"
                   and maintenance.get("task_id") == base
                   and maintenance.get("authorization") == "2026-10-16 user authorized isolated performance comparison"
                   and str(maintenance.get("continuation_id", "")).startswith(base + "-continuation-")
                   and not any(a["task_id"] == maintenance["continuation_id"] for a in attempts()))
        if not planned and len(recovered) >= 2:
            raise RuntimeError(f"Two recovery attempts exhausted for {name}; preserve the last checkpoint and logs")
        job = dict(job, argv=list(job["argv"]))
        job["id"] = maintenance["continuation_id"] if planned else base + "-recovery-" + str(len(recovered) + 1)
        job["recovery_reason"] = ("User-authorized performance comparison finished; resume the preserved model, optimizer, RNG and cursor. Diagnostic trials do not count as training."
                                  if planned else "Offline continuation after inspected recoverable process failure; preserve original data, model, optimizer and cumulative usage.")
        if name.startswith("train-"):
            checkpoint = OUTPUT / "training" / name.removeprefix("train-") / "checkpoint.pt"
            if checkpoint.is_file():
                job["argv"] += ["--resume", str(CONTAINER_OUTPUT / checkpoint.relative_to(OUTPUT))]
        elif name.startswith("predict-"):
            # Keep incomplete inference attempts; a fresh deterministic export
            # of both scenes avoids mixing partially written files with results.
            directory = OUTPUT / "predictions" / name.removeprefix("predict-")
            if directory.exists():
                directory.resolve().relative_to(OUTPUT.resolve())
                saved = OUTPUT / "incomplete-predictions" / (directory.name + "-" + job["id"])
                saved.parent.mkdir(exist_ok=True)
                directory.rename(saved)
    # The first real steps peaked below 10 GiB. Reserve 2 GiB headroom before
    # a new worker; existing jobs are never killed to enforce this check.
    while True:
        free = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().strip())
        if free >= 12288 and shutil.disk_usage(OUTPUT).free >= 10 * 1024**3:
            break
        status("waiting_for_resources", next_stage=name, free_gpu_mib=free,
               free_disk_bytes=shutil.disk_usage(OUTPUT).free)
        time.sleep(60)
    gpu(job, name)


def joint_training():
    """Finish both methods and freeze both scenes before opening evaluation GT."""
    with (OUTPUT / "server-controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            wait_for_existing()
            for sid in ("scene0191_00", "scene0119_00"):
                path = OUTPUT / "train-scenes" / sid / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
                if not path.is_file():
                    raise FileNotFoundError(f"Training reconstruction must finish first: {path}")
            gpu_once(dict(id="joint-instance-20261015-native-parity-fma",
                argv=["/bin/bash", "/saga-runtime/entrypoint.sh", "baseline",
                    "/root/autodl-tmp/saga/conda/envs/saga/bin/python", LAUNCH,
                    "check_native_rendering.py", "--scene-root",
                    "/root/autodl-tmp/saga/data/scannet-saga/scene0025_01", "--output",
                    str(CONTAINER_OUTPUT / "native-parity-fma.json")],
                cwd="/saga-runtime/joint-instance",
                purpose="Confirm native contribution ordering after reproducing and fixing fused depth arithmetic"),
                "native-parity-fma")
            parity = json.loads((OUTPUT / "native-parity-fma.json").read_text())
            if parity["status"] != "numerical_agreement":
                raise RuntimeError("Native contribution comparison still differs; inspect its actual pixel errors")
            for sid in ("scene0191_00", "scene0119_00", "scene0025_01", "scene0645_00"):
                if not (OUTPUT / "inputs-native" / (sid + ".npz")).is_file():
                    run_runtime([LAUNCH, "prepare_inputs.py", "--evidence",
                        str(CONTAINER_OUTPUT / "evidence" / sid), "--output",
                        str(CONTAINER_OUTPUT / "inputs-native" / (sid + ".npz"))], "prepare-inputs-" + sid)
            if not (OUTPUT / "manifest.json").is_file():
                run_runtime([LAUNCH, "prepare_manifest.py"], "prepare-training-labels")
            manifest = str(CONTAINER_OUTPUT / "manifest.json")
            for mode in ("category", "generic"):
                output = str(CONTAINER_OUTPUT / "training" / mode)
                gpu_once(dict(id="joint-instance-20261015-train-" + mode,
                    argv=["/usr/bin/env", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                        DEV2_PYTHON, LAUNCH, "module", "train", "--manifest", manifest,
                        "--output", output, "--mode", mode, "--device", "cuda", "--seed", "0",
                        "--epochs", "500", "--max-steps", "1000", "--objects", "32", "--regions", "4",
                        "--hidden-dim", "32", "--iterations", "2", "--learning-rate", "0.0003",
                        "--calibration-steps", "50", "--view-dropout", "0.2", "--ray-dropout", "0.1",
                        "--diagnostic-every", "100"], cwd="/saga-runtime/joint-instance",
                    purpose=f"Full-scene {mode} training with equal optimizer steps; training-only learning diagnostics",
                    training_scenes=["scene0191", "scene0119"], required_inputs=[manifest]),
                    "train-" + mode)
            for mode in ("category", "generic"):
                checkpoint = str(CONTAINER_OUTPUT / "training" / mode / "checkpoint.pt")
                gpu_once(dict(id="joint-instance-20261015-predict-" + mode,
                    argv=[DEV2_PYTHON, LAUNCH, "module", "predict", "--checkpoint", checkpoint,
                        "--manifest", manifest, "--output", str(CONTAINER_OUTPUT / "predictions" / mode),
                        "--device", "cuda", "--class-threshold", "0.5"],
                    cwd="/saga-runtime/joint-instance", purpose=f"Freeze both complete evaluation scenes for {mode} before labels",
                    required_inputs=[checkpoint, manifest]), "predict-" + mode)
            run_runtime([LAUNCH, "evaluate_runs.py", *(["--resume"] if (OUTPUT / "comparison.json").exists() else [])], "paired-evaluation")
            status("complete", completed=["category_training", "generic_training", "frozen_predictions", "paired_evaluation"],
                   next="Inspect the paired scene metrics and fifteen diagnostic figures")
        except BaseException as error:
            status("needs_attention", error=f"{type(error).__name__}: {error}")
            raise


def main():
    with (OUTPUT / "server-controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status("started", automatic_stages=["two_training_reconstructions", "shared_training_image_evidence", "original_baseline_diagnostics"],
                   stop_before="native-renderer acceptance and joint-instance training")
            wait_for_existing()
            for sid in ("scene0191_00", "scene0119_00"):
                scene = OUTPUT / "train-scenes" / sid
                ply = scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
                if not ply.is_file():
                    job = json.loads((scene / "reconstruction-job.json").read_text())
                    job["id"] += "-baseline-runtime"
                    job["argv"] = ["/bin/bash", "/saga-runtime/entrypoint.sh", "baseline",
                                   "/root/autodl-tmp/saga/conda/envs/saga/bin/python", *job["argv"][1:]]
                    previous = [a for a in attempts() if a["task_id"] == job["id"]]
                    if previous:
                        last = previous[-1]
                        if last["status"] != "interrupted" or not any(
                                word in str(last.get("reason", "")) for word in ("SupervisorInterrupted", "SIGHUP", "signal")):
                            raise RuntimeError(f"{sid} has a prior failed run requiring inspection: {last}")
                        job["recovery_reason"] = "User shut down the local computer; the interrupted SSH-owned stage is now run once by the detached server controller."
                    gpu(job, "reconstruct-" + sid)
                if not ply.is_file() or ply.stat().st_size < 1024:
                    raise RuntimeError(f"Missing completed reconstruction: {ply}")
                run_runtime([LAUNCH, "prepare_evidence_images.py", "--scene-root",
                    str(CONTAINER_OUTPUT / "train-scenes" / sid), "--output",
                    str(CONTAINER_OUTPUT / "evidence" / sid)], "select-images-" + sid)
            evidence_roots = [str(CONTAINER_OUTPUT / "evidence" / sid) for sid in ("scene0191_00", "scene0119_00")]
            job = dict(id="joint-instance-20261015-evidence-training",
                argv=["/bin/bash", "/saga-runtime/entrypoint.sh", "baseline",
                      "/root/autodl-tmp/saga/conda/envs/saga/bin/python", LAUNCH,
                      "extract_image_evidence.py", "--evidence-roots", *evidence_roots],
                cwd="/saga-runtime/joint-instance",
                purpose="Shared frozen DINOv2 and grouped SAM evidence on independent official training scenes",
                training_scenes=["scene0191", "scene0119"],
                required_inputs=[str(Path(root) / "selected-views.json") for root in evidence_roots])
            gpu(job, "training-evidence")
            for sid in ("scene0191_00", "scene0119_00"):
                root = OUTPUT / "evidence" / sid
                selection = json.loads((root / "selected-views.json").read_text())
                for name in selection["views"]:
                    stem = Path(name).stem
                    for path in (root / "features" / (stem + ".npy"), root / "proposals" / (stem + ".npz"),
                                 root / "proposals" / (stem + ".groups.json")):
                        if not path.is_file() or path.stat().st_size == 0:
                            raise RuntimeError(f"Missing evidence artifact: {path}")
            run_runtime([LAUNCH, "evaluate_diagnostics.py", "--root", "/root/autodl-tmp/saga",
                "--baseline", str(CONTAINER_OUTPUT / "original-b0"), "--output",
                str(CONTAINER_OUTPUT / "b0-original-diagnostics-complete")], "original-baseline-diagnostics")
            status("ready_for_acceptance", completed=["two_training_reconstructions", "shared_training_image_evidence", "original_baseline_diagnostics"],
                   next="Validate native all-contributor renderer, rebuild scene inputs, then equal-budget category/generic training")
        except BaseException as error:
            status("needs_attention", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--joint", action="store_true", help="Continue prepared scenes through paired training and evaluation")
    args = parser.parse_args()
    if args.detach:
        with (OUTPUT / "server-controller.log").open("ab") as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *(["--joint"] if args.joint else [])],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, close_fds=True,
                cwd=str(OUTPUT))
        print(json.dumps(dict(pid=child.pid, detached=True, status_file=str(OUTPUT / "server-status.json"))))
    else:
        joint_training() if args.joint else main()
