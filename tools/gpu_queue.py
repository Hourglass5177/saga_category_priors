"""GPU job runner for a shared card: start jobs as soon as there is room.

The only resource gate is free VRAM (``memory.free``). Jobs that already produced their
``done_when`` marker are skipped, so the queue can be restarted at any time.

Job lines (jsonl)::

    {"name": ..., "cmd": [...], "cwd": ..., "env": {...}, "done_when": path,
     "need_mib": 16000,          # optional, overrides --need; 0 = CPU job, no VRAM gate
     "after": ["other-job"]}     # optional, start only after these completed successfully

``--workers N`` runs up to N jobs at once. After starting a GPU job the queue waits
``--settle`` seconds before starting another GPU job, so the new process' memory shows up
in ``memory.free`` first. A failed job is retried ``--retries`` times (OOM on a shared card
is the usual cause); jobs whose dependency failed are skipped and reported.

    setsid nohup python tools/gpu_queue.py --jobs queue.jsonl --status queue-status.json \
        --need 16000 --workers 2 > queue.log 2>&1 < /dev/null &
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Callable


def free_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return int(out.split()[0])


def write(path: Path, value: dict) -> None:
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(part, path)


def load_jobs(path: Path) -> list[dict]:
    jobs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    names = [job["name"] for job in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate job names in " + str(path))
    known = set(names)
    for job in jobs:
        missing = [dep for dep in job.get("after", []) if dep not in known]
        if missing:
            raise SystemExit(f"{job['name']}: unknown dependencies {missing}")
    return jobs


class Queue:
    def __init__(self, jobs: list[dict], *, need: int, workers: int, settle: float,
                 retries: int, log_dir: Path, status: Path,
                 free: Callable[[], int] = free_mib, clock: Callable[[], float] = time.time):
        self.pending = list(jobs)
        self.need, self.workers, self.settle, self.retries = need, workers, settle, retries
        self.log_dir, self.status_path = log_dir, status
        self.free, self.clock = free, clock
        self.running: dict[str, tuple[subprocess.Popen, object, dict, str]] = {}
        self.attempts: dict[str, int] = {}
        self.last_gpu_start = float("-inf")
        self.state = {"pid": os.getpid(), "need_mib": need, "workers": workers,
                      "phase": "starting", "running": {}, "completed": [], "failed": [],
                      "skipped": []}

    def job_need(self, job: dict) -> int:
        return int(job.get("need_mib", self.need))

    def save(self) -> None:
        self.state["running"] = {name: log for name, (_, _, _, log) in self.running.items()}
        self.state["pending"] = len(self.pending)
        write(self.status_path, self.state)

    def skip_done(self) -> None:
        keep = []
        for job in self.pending:
            if job.get("done_when") and Path(job["done_when"]).exists():
                self.state["completed"].append(job["name"])
            else:
                keep.append(job)
        self.pending = keep

    def reap(self) -> bool:
        changed = False
        for name, (proc, handle, job, log) in list(self.running.items()):
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            del self.running[name]
            changed = True
            print(f"{name} exit {code}", flush=True)
            if code == 0:
                self.state["completed"].append(name)
            elif self.attempts[name] <= self.retries:
                self.pending.insert(0, job)
                print(f"{name} retry {self.attempts[name]}/{self.retries}", flush=True)
            else:
                self.state["failed"].append({"name": name, "returncode": code, "log": log})
        return changed

    def drop_blocked(self) -> None:
        failed = {item["name"] for item in self.state["failed"]}
        failed |= {item["name"] for item in self.state["skipped"]}
        changed = True
        while changed:
            changed = False
            for job in list(self.pending):
                bad = [dep for dep in job.get("after", []) if dep in failed]
                if bad:
                    self.pending.remove(job)
                    self.state["skipped"].append({"name": job["name"], "failed_deps": bad})
                    failed.add(job["name"])
                    changed = True

    def next_ready(self) -> dict | None:
        done = set(self.state["completed"])
        free = None
        for job in self.pending:
            if not all(dep in done for dep in job.get("after", [])):
                continue
            need = self.job_need(job)
            if need > 0:
                if self.clock() - self.last_gpu_start < self.settle:
                    continue
                if free is None:
                    free = self.free()
                    self.state["free_mib"] = free
                if free < need:
                    continue
            return job
        return None

    def start(self, job: dict) -> None:
        name = job["name"]
        self.pending.remove(job)
        self.attempts[name] = self.attempts.get(name, 0) + 1
        log = self.log_dir / f"{name}-{int(self.clock())}-a{self.attempts[name]}.log"
        env = os.environ.copy()
        env.update(job.get("env", {}))
        handle = log.open("w")
        proc = subprocess.Popen(job["cmd"], cwd=job.get("cwd"), env=env,
                                stdout=handle, stderr=subprocess.STDOUT)
        self.running[name] = (proc, handle, job, str(log))
        if self.job_need(job) > 0:
            self.last_gpu_start = self.clock()
        print(f"start {name} -> {log}", flush=True)

    def step(self) -> bool:
        """One scheduling round. Returns False once nothing is pending or running."""
        self.reap()
        self.drop_blocked()
        started = False
        while len(self.running) < self.workers:
            job = self.next_ready()
            if job is None:
                break
            self.start(job)
            started = True
        self.state["phase"] = "running" if self.running else ("waiting" if self.pending
                                                              else "complete")
        self.save()
        return bool(self.pending or self.running) or started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--need", type=int, default=12000,
                        help="free MiB required to start a job without its own need_mib")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--settle", type=float, default=120,
                        help="seconds between two GPU job starts")
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--poll", type=int, default=30, help="seconds between rounds")
    parser.add_argument("--log-dir", type=Path)
    args = parser.parse_args()
    args.status.parent.mkdir(parents=True, exist_ok=True)
    log_dir = args.log_dir or args.status.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    import fcntl
    lock = args.status.with_suffix(".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another queue instance holds the lock", flush=True)
        return 0

    queue = Queue(load_jobs(args.jobs), need=args.need, workers=args.workers,
                  settle=args.settle, retries=args.retries, log_dir=log_dir,
                  status=args.status)
    queue.skip_done()
    while queue.step():
        time.sleep(args.poll)
    return 0 if not (queue.state["failed"] or queue.state["skipped"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
