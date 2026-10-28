"""Serial host/DEV2 stage controller; resource waits allocate no CUDA memory."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .supervised import CategoryLedger, HOST_LEDGER, OUTPUT, VERSION, validate_job


RUNTIME = Path("/home/hust/3dgs-research/runtime")
HOST_PYTHON = RUNTIME / "category-relations/venv/bin/python"
SAGA_RUN = RUNTIME / "category-relations/saga-run"


def container_path(path):
    value = str(path)
    prefix = str(RUNTIME)
    if value == prefix or value.startswith(prefix + "/"):
        return "/saga-runtime" + value[len(prefix):]
    return value


def stage_job(raw, code_root):
    job = dict(raw)
    validate_job(job)
    job.setdefault("mode", "host")
    if job["mode"] not in {"host", "dev2"}:
        raise ValueError("Runtime mode must be host or dev2")
    job["code_root"] = container_path(code_root) if job["mode"] == "dev2" else str(code_root)
    job.setdefault("cwd", job["code_root"])
    if job["mode"] == "dev2":
        job["cwd"] = container_path(job["cwd"])
        job["required_inputs"] = [container_path(p) for p in job.get("required_inputs", [])]
    return job


def supervisor_command(job, path, host_python=HOST_PYTHON):
    bootstrap = (
        "import runpy,sys;sys.path.insert(0," + repr(job["code_root"]) + ");"
        "runpy.run_module('experiments.category_relations.supervised',run_name='__main__')"
    )
    args = ["-c", bootstrap, "--job", str(path)]
    if job["mode"] == "host":
        return [str(host_python), *args, '--sudo-password-stdin']
    return [str(SAGA_RUN), "dev2", *(["--gpu"] if job.get("kind", "gpu") == "gpu" else []),
            "--ledger-write", *args]


def available_gpu_mib():
    result = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    return int(result.stdout.strip())


def write_status(path, state):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({**state, "updated_at": time.time()}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def wait_resources(job, ledger, status_path, poll_seconds):
    if job.get("kind", "gpu") == "cpu":
        return
    required = int(job.get("required_free_mib", 16000))
    stable_seconds = int(job.get("resource_stable_seconds", 180))
    if required <= 0:
        raise ValueError("GPU stage needs a positive required_free_mib")
    if stable_seconds < 0:
        raise ValueError("Resource stability duration cannot be negative")
    ready_since = None
    while True:
        active = [a["task_id"] for a in ledger.status()["active"] if a["gpu_count"]]
        free = available_gpu_mib()
        now = time.monotonic()
        if not active and free >= required:
            if ready_since is None:
                ready_since = now
            if now - ready_since >= stable_seconds:
                return
        else:
            ready_since = None
        write_status(status_path, {"status": "waiting_for_resources", "job": job["id"],
                                  "free_mib": free, "required_free_mib": required, "active_tasks": active,
                                  "stable_seconds": 0 if ready_since is None else now - ready_since,
                                  "required_stable_seconds": stable_seconds})
        time.sleep(poll_seconds)


def run_stage(command, logfile, sudo_password=None):
    """Forward cancellation to the running supervisor; it owns worker cleanup."""
    child = None
    received = []

    def cancel(signum, _frame):
        received.append(signum)
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    handled = (signal.SIGTERM, signal.SIGINT)
    previous = {signum: signal.signal(signum, cancel) for signum in handled}
    try:
        with logfile.open("ab", buffering=0) as stream:
            child = subprocess.Popen(command, stdin=subprocess.PIPE if sudo_password is not None else subprocess.DEVNULL,
                                     stdout=stream, stderr=stream)
            if sudo_password is not None:
                try:
                    child.stdin.write(sudo_password)
                    child.stdin.flush()
                except BrokenPipeError:
                    pass  # An early runner failure is reported by its exit code.
                finally:
                    try:
                        child.stdin.close()
                    except BrokenPipeError:
                        pass
            if received:
                child.send_signal(received[-1])
            code = child.wait()
        return 128 + received[-1] if received else code
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def memory_recovery(job, attempt, ledger):
    """Only retry a measured CUDA allocation failure after verified cleanup.

    Resource attempts retain the same task specification, model and outputs.
    Non-memory failures, incomplete cleanup and repeated identical requirements
    stop for inspection; this is not an unconditional restart loop.
    """
    from .memory import latest_failure
    if not job.get('measure_memory') or attempt.get('status') != 'failed':
        return False
    state = ledger.status()
    if state['active']:
        return False
    prior = [a for a in state['attempts'] if a['task_id'] == job['id']]
    automatic = sum(str(a.get('recovery_reason', '')).startswith('Measured CUDA memory recovery:') for a in prior)
    if automatic >= 2:
        return False
    record, source = latest_failure(job['memory_stage'], attempt['started_at'])
    if record is None:
        return False
    required = record['required_free_mib_from_failure']
    previous = int(job['required_free_mib'])
    # A higher availability requirement is the concrete change for this retry.
    # Leave a small margin for other jobs' changing allocations after admission.
    required = max(int(required), previous + 256)
    job['required_free_mib'] = required
    job['recovery_reason'] = (f'Measured CUDA memory recovery: {attempt["lease_id"]}; '
        f'previous admission {previous} MiB; failed live allocation measured in {source}; '
        f'require {required} MiB before resuming only missing records. '
        'Model, prompts, precision, image/token budgets and original accounting unchanged.')
    write_status(OUTPUT/'control'/f'{job["id"]}-resources.json', dict(
        required_free_mib=required, recovery_reason=job['recovery_reason'], measurement=str(source)))
    return True


def run_plan(plan, poll_seconds=60, sudo_password=None):
    import fcntl  # Controller is hosted on the L40 Linux machine.

    if not 1 <= poll_seconds <= 60:
        raise ValueError("Resource polling interval must be between one and sixty seconds")
    code_root = Path(plan["code_root"]).resolve()
    if not code_root.is_relative_to(RUNTIME):
        raise ValueError("Shared source must be inside the runtime bind mount")
    jobs = [stage_job(raw, code_root) for raw in plan["jobs"]]
    if not jobs or len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Plan must contain uniquely named stages")
    control = OUTPUT / "control"
    control.mkdir(parents=True, exist_ok=True)
    job_dir = control / "jobs"
    job_dir.mkdir(exist_ok=True)
    log_dir = OUTPUT / "jobs"
    log_dir.mkdir(exist_ok=True)
    status_path = control / "controller-status.json"
    ledger = CategoryLedger(HOST_LEDGER, VERSION)
    if not HOST_LEDGER.is_file():
        raise FileNotFoundError(HOST_LEDGER)
    with (control / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = []
        for job in jobs:
            saved_resource = control / f'{job["id"]}-resources.json'
            if saved_resource.exists():
                saved = json.loads(saved_resource.read_text())
                job.update({key:saved[key] for key in ('required_free_mib', 'recovery_reason')})
            prior = [a for a in ledger.status()["attempts"] if a["task_id"] == job["id"]]
            if any(a["status"] == "complete" for a in prior):
                completed.append(job["id"])
                continue
            if prior:
                recovery = job.get("recovery_reason")
                if (prior[-1]["status"] == "running" or not recovery
                        or prior[-1].get("recovery_reason") == recovery):
                    write_status(status_path, {"status": "stopped_prior_attempt", "job": job["id"],
                                              "prior_status": prior[-1]["status"], "completed": completed})
                    return 1
            while True:
                wait_resources(job, ledger, status_path, poll_seconds)
                path = job_dir / (job["id"] + ".json")
                path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
                write_status(status_path, {"status": "running", "job": job["id"], "completed": completed})
                command = supervisor_command(job, path, plan.get("host_python", HOST_PYTHON))
                code = run_stage(command, log_dir / (job["id"] + ".supervisor.log"),
                                 sudo_password=sudo_password)
                result_path = log_dir / (job["id"] + ".json")
                result = json.loads(result_path.read_text()) if result_path.exists() else {}
                attempts = [a for a in ledger.status()['attempts'] if a['task_id'] == job['id']]
                if attempts and result.get('lease_id') != attempts[-1]['lease_id']:
                    result = dict(task_id=job['id'], lease_id=attempts[-1]['lease_id'],
                        status=attempts[-1]['status'], process_complete=False,
                        reason='Current supervisor did not finalize a result; see its log and active lease')
                if not code and result.get('process_complete'):
                    break
                if attempts and memory_recovery(job, attempts[-1], ledger):
                    continue
                write_status(status_path, {"status": "failed", "job": job["id"], "returncode": code,
                                          "result": result, "completed": completed})
                return code or 1
            completed.append(job["id"])
        write_status(status_path, {"status": "complete", "completed": completed})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--sudo-password-stdin", action="store_true",
                        help="Read one password line into memory for the private DEV2 sudo runner")
    args = parser.parse_args()
    password = None
    if args.sudo_password_stdin:
        password = sys.stdin.buffer.readline()
        if not password or password in {b"\n", b"\r\n"}:
            parser.error("Expected one password line on stdin")
        password = password.rstrip(b"\r\n") + b"\n"
    return run_plan(json.loads(args.plan.read_text(encoding="utf-8")), args.poll_seconds, password)


if __name__ == "__main__":
    raise SystemExit(main())
