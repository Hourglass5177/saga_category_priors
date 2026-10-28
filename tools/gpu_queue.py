"""Sequential GPU job runner: start the next job as soon as the card has room.

Shared machine, so the only gate is free VRAM. No process count, no utilisation
threshold, no double check, no host-memory or disk dance: if ``memory.free`` is
enough, run. Jobs that already produced their marker are skipped, so the queue
can be restarted at any time.

    setsid nohup python tools/gpu_queue.py \
        --jobs configs/queue/jobs.jsonl --status /mnt/data/.../queue-status.json \
        --need 12000 > /mnt/data/.../queue.log 2>&1 &
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path


def free_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return int(out.split()[0])


def write(path: Path, value: dict) -> None:
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(part, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--need", type=int, default=12000, help="free MiB required to start")
    parser.add_argument("--poll", type=int, default=60, help="seconds between VRAM checks")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--once", action="store_true", help="run at most one job, then exit")
    args = parser.parse_args()
    args.status.parent.mkdir(parents=True, exist_ok=True)
    log_dir = args.log_dir or args.status.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    lock = args.status.with_suffix(".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another queue instance holds the lock", flush=True)
        return 0

    jobs = [json.loads(line) for line in args.jobs.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    state = {"pid": os.getpid(), "need_mib": args.need, "phase": "starting",
             "completed": [], "failed": []}
    write(args.status, state)

    for job in jobs:
        name = job["name"]
        if job.get("done_when") and Path(job["done_when"]).exists():
            state["completed"].append(name)
            write(args.status, state)
            continue
        state.update(phase="waiting", next_job=name)
        write(args.status, state)
        while True:
            available = free_mib()
            if available >= args.need:
                break
            state["free_mib"] = available
            write(args.status, state)
            time.sleep(args.poll)

        log = log_dir / f"{name}-{int(time.time())}.log"
        state.update(phase="running", job=name, log=str(log), free_mib=free_mib())
        write(args.status, state)
        print(f"start {name} -> {log}", flush=True)
        env = os.environ.copy()
        env.update(job.get("env", {}))
        with log.open("w") as handle:
            code = subprocess.run(job["cmd"], cwd=job.get("cwd"), env=env,
                                  stdout=handle, stderr=subprocess.STDOUT).returncode
        if code == 0:
            state["completed"].append(name)
        else:
            state["failed"].append({"name": name, "returncode": code, "log": str(log)})
        state.update(phase="job_finished", job=name, returncode=code)
        write(args.status, state)
        print(f"{name} exit {code}", flush=True)
        if args.once:
            break
        time.sleep(10)

    state["phase"] = "complete"
    write(args.status, state)
    return 0 if not state["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
