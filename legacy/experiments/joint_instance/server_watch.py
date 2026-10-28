"""Offline, finite recovery for this experiment; never terminates live work."""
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

from server_continue import OUTPUT, CONTAINER_OUTPUT, attempts, write

CONTROLLER = Path(__file__).with_name("server_continue.py")
STATE = OUTPUT / "watch-status.json"
RECOVERABLE = ("out of memory", "outofmemoryerror", "no space left", "input/output error",
               "device or resource busy", "brokenpipeerror", "connectionreseterror",
               "supervisorinterrupted", "keyboardinterrupt", "sigterm",
               "command exited -9", "command exited 137", "command exited -15", "command exited 143")


def identity(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return None
    fields = text[text.rfind(")") + 2:].split()
    return None if fields[0] in ("Z", "X") else fields[19]


def cleanup():
    """Only obsolete checkpoints from the completed, explicitly named rebuild."""
    model = OUTPUT / "train-scenes/scene0119_00/output_models"
    final = model / "point_cloud/iteration_30000/scene_point_cloud.ply"
    if not final.is_file() or not (model / "chkpnt30000.pth").is_file():
        return 0
    reclaimed = 0
    # Retain final and penultimate reconstruction checkpoints, all raw inputs,
    # every trained-model checkpoint, evidence, predictions and failure logs.
    for step in (5000, 10000, 15000, 20000):
        path = model / f"chkpnt{step}.pth"
        path.resolve().relative_to(OUTPUT.resolve())
        if path.is_file():
            reclaimed += path.stat().st_size
            path.unlink()
    return reclaimed


def save(stage, restarts, **extra):
    write(STATE, dict(stage=stage, pid=os.getpid(), updated_at=time.time(),
                     restarts=restarts, maximum_restarts=2,
                     free_disk_bytes=shutil.disk_usage(OUTPUT).free, **extra))


def main():
    with (OUTPUT / "server-watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads(STATE.read_text()) if STATE.exists() else {}
        restarts = old.get("restarts", 0)
        reclaimed = cleanup()
        while True:
            record = json.loads((OUTPUT / "server-status.json").read_text())
            pid = record.get("pid")
            started = identity(pid) if pid else None
            if started is not None:
                save("following_live_controller", restarts, controller_pid=pid,
                     reclaimed_bytes=reclaimed, controller_stage=record["stage"])
                while identity(pid) == started:
                    time.sleep(30)
                    record = json.loads((OUTPUT / "server-status.json").read_text())
                    save("following_live_controller", restarts, controller_pid=pid,
                         controller_stage=record["stage"])
            record = json.loads((OUTPUT / "server-status.json").read_text())
            if record["stage"] == "complete":
                save("complete", restarts)
                return
            try:
                records = attempts()
            except (json.JSONDecodeError, KeyError):
                time.sleep(5)
                continue  # A concurrent append is not a reason to rewrite a ledger.
            if any(row["status"] == "running" for row in records):
                save("needs_attention", restarts, reason="Controller exited with a recorded active worker; no unsafe lease reset or duplicate launch")
                return
            last = records[-1] if records else {}
            log = ""
            directory = last.get("owner_identity", {}).get("attempt_dir", "")
            if directory.startswith(str(CONTAINER_OUTPUT) + "/jobs/"):
                path = OUTPUT / Path(directory).relative_to(CONTAINER_OUTPUT) / "stderr.log"
                if path.is_file():
                    log = path.read_text(errors="replace")[-24000:].lower()
            error = str(record.get("error", "")).lower()
            evaluation_resume = (OUTPUT / "comparison.json").is_file() and "paired-evaluation" in error
            failure = log + error + str(last.get("reason", "")).lower()
            retryable = evaluation_resume or any(word in failure for word in RECOVERABLE)
            if not retryable or restarts >= 2:
                save("needs_attention", restarts, reason=record.get("error", "Unexpected controller exit"),
                     recovery_eligible=retryable)
                return
            # No live lease exists. Resource availability is checked by the new
            # controller before each GPU launch; no elapsed-time cutoff is used.
            restarts += 1
            save("recovering", restarts, previous_error=record.get("error"))
            with (OUTPUT / "server-controller.log").open("ab") as stream:
                child = subprocess.Popen([sys.executable, str(CONTROLLER), "--joint"],
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                    start_new_session=True, close_fds=True, cwd=str(OUTPUT))
            # Follow the exact launched process until it exits; never infer a
            # hang from an unchanged metric or checkpoint timestamp.
            while child.poll() is None:
                time.sleep(30)
            save("controller_exited", restarts, returncode=child.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if args.detach:
        with (OUTPUT / "server-watch.log").open("ab") as stream:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve())],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                start_new_session=True, close_fds=True, cwd=str(OUTPUT))
        print(json.dumps(dict(pid=child.pid, detached=True, status_file=str(STATE))))
    else:
        main()
