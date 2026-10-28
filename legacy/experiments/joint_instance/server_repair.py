"""Queue paired repair behind ScanNet++ and measured resource probes.

The original supervisor owns every GPU attempt. Failures stop here for diagnosis;
this controller never blindly retries or increments the formal training budget.
"""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from server_continue import RUNTIME, LAUNCH, DEV2_PYTHON, attempts, write

ROOT = Path("/mnt/data/3dgs-research/outputs/joint-instance-backbone-repair-20261017")
PREFIX = "joint-instance-backbone-repair-20261017-"
SCENES = ["scene0191_00", "scene0119_00"]
SOURCE = "/saga-validation/joint-instance/training/generic/checkpoint.pt"
# The old two-scene run actually reserved at most 7,520,387,072 bytes. The
# first probes retain that envelope rounded to GiB, rather than claiming an
# unmeasured larger allocation. An OOM needs diagnosed chunk/recompute changes.
MEMORY = 8 * 1024**3


def status(stage, **kwargs):
    value = dict(stage=stage, pid=os.getpid(), updated_at=time.time(), **kwargs)
    write(ROOT / "status.json", value)
    print(json.dumps(value), flush=True)


def gpu(name, repaired, probe):
    task_id = PREFIX + name
    recovery_file = ROOT/"recoveries.json"
    recovery = json.loads(recovery_file.read_text()).get(name) if recovery_file.exists() else None
    if recovery:
        if recovery.get("number") not in (1, 2) or not recovery.get("reason"):
            raise ValueError("Recovery requires a diagnosed reason and number 1 or 2")
        task_id += "-recovery-" + str(recovery["number"])
    previous = [a for a in attempts() if a["task_id"] == task_id]
    if previous:
        if previous[-1]["status"] == "complete":
            return
        raise RuntimeError(f"{task_id} already has an unfinished/failed attempt; diagnose before recovery (maximum two)")
    while True:
        active = [a for a in attempts() if a["status"] == "running"]
        free = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
        if not active and free >= MEMORY//1024**2 + 2048 and shutil.disk_usage(ROOT).free >= 20*1024**3:
            break
        status("waiting_for_resources", next_stage=name, free_gpu_mib=free, active_tasks=[a["task_id"] for a in active])
        time.sleep(30)
    output = ROOT / ("probes" if probe else "arms") / ("B" if repaired else "A")
    initialization = ["--resume", str(output/"checkpoint.pt")] if recovery and not probe and (output/"checkpoint.pt").exists() else ["--initialize-from", SOURCE]
    argv = [DEV2_PYTHON, LAUNCH, "run_repair.py", "--manifest", str(ROOT/"manifest.json"),
            "--output", str(output), *initialization,
            "--full-image-cache", str(ROOT/"full-image"), "--memory-budget-bytes", str(MEMORY)]
    if repaired:
        argv.append("--repair-backbone")
    if probe:
        argv.append("--probe")
    job = dict(id=task_id, argv=argv, cwd="/saga-runtime/joint-instance", training_scenes=SCENES,
        purpose="Training-only paired common-backbone repair; finite-gradient resource probe" if probe else
                "Training-only paired common-backbone repair; exactly 200 new optimization steps, no evaluation GT",
        required_inputs=[SOURCE, str(ROOT/"manifest.json"), str(ROOT/"counterexamples-passed.json"), str(ROOT/"preparation.json")])
    if recovery:
        job["recovery_reason"] = recovery["reason"]
    job_path = ROOT / (name+"-job.json")
    write(job_path, job); os.chown(job_path, 1000, 1000)
    status(name)
    with (ROOT/(name+".log")).open("ab") as log:
        result = subprocess.run([str(RUNTIME), "dev2", "--gpu", "--ledger-write", LAUNCH,
                                 "supervised.py", "--job", str(job_path)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} failed; inspect supervisor/worker log before any recovery")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT/"controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(ROOT/"authorization.json", dict(date="2026-10-17", prefix=PREFIX, scenes=SCENES,
        shared_checkpoint=SOURCE, optimizer="fresh AdamW", steps_per_arm=200, seed=0, learning_rate=.0003,
        view_dropout=.2, rectangle_ray_dropout=0., iterations=2, objects=32, regions=4, hidden_dim=32,
        checkpoints=[0, 50, 100, 150, 200], no_evaluation_gt=True, maximum_diagnosed_recoveries=2,
        initial_memory_budget_bytes=MEMORY, elapsed_time_limit=None, original_ledger=True))
    while True:
        prep_path = ROOT/"preparation-status.json"
        prep = json.loads(prep_path.read_text()) if prep_path.exists() else {}
        if prep.get("stage") == "failed":
            raise RuntimeError("CPU full-image preparation failed; inspect preparation.log")
        pp_path = Path("/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017/status.json")
        pp = json.loads(pp_path.read_text()) if pp_path.exists() else {}
        if prep.get("stage") == "ready" and (ROOT/"counterexamples-passed.json").exists() and pp.get("stage") == "ready_for_targets":
            break
        status("waiting_for_preparation", preparation_stage=prep.get("stage"), scannetpp_stage=pp.get("stage"))
        time.sleep(30)
    gpu("probe-A", False, True)
    gpu("probe-B", True, True)
    for arm in ("A", "B"):
        result = json.loads((ROOT/"probes"/arm/"probe-passed.json").read_text())
        if not result["finite_gradients"] or result["formal_steps"] != 0:
            raise RuntimeError("Resource probes did not pass")
    gpu("train-A", False, False)
    gpu("train-B", True, False)
    status("paired_training_complete", next="Compare complete training scenes and fixed omission/merge cases; preserve negative results")
    with (ROOT/"report.log").open("ab") as log:
        result = subprocess.run([str(RUNTIME), "dev2", LAUNCH, "report_repair.py"],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError("Paired training finished; CPU report failed, inspect report.log without retraining")
    status("complete", next="Review training-only paired metrics, all instances and fixed figures before deciding ScanNet++ learning")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("failed", error=repr(error))
        raise
