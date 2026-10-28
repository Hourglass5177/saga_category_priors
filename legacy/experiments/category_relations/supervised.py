"""Run one authorized category-relation stage in the original study ledger."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from category_priors.object_verification.study import StudyLedger
from category_priors.object_verification.supervisor import run_supervised_task


VERSION = "dev2-object-scope-v2-20260909"
PREFIX = "category-relations-20261018-"
OUTPUT = Path("/mnt/data/3dgs-research/outputs/category-relations-20261018")
HOST_LEDGER = Path("/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/artifacts/dev2-object-scope-v2-20260909/study-ledger.jsonl")
CONTAINER_LEDGER = Path("/root/autodl-tmp/saga/artifacts/dev2-object-scope-v2-20260909/study-ledger.jsonl")
SCENES = {"scene0025_01", "scene0645_00"}
AUTHORIZATION = (
    "2026-10-18 user authorized one complete paired category-relation experiment on "
    "scene0025_01 and scene0645_00: frozen Gaussian/SAGA/G2, groups A/B/C/D/E, "
    "B0 and historical B_initial, all predictions frozen before evaluation, all "
    "374 C0 sources and both 38/103-GT reporting scopes retained. No backbone "
    "training or scene expansion; original cumulative accounting; no elapsed-time cutoff."
)


class CategoryLedger(StudyLedger):
    """Retain cumulative accounting without the superseded elapsed-time budget."""

    def start_attempt(self, task_id, **kwargs):
        kwargs["enforce_gpu_budget"] = False
        return super().start_attempt(task_id, **kwargs)


def validate_job(job):
    if not re.fullmatch(re.escape(PREFIX) + r"[A-Za-z0-9_.-]+", str(job.get("id", ""))):
        raise ValueError("Job ID must belong to the authorized category-relation batch")
    if set(job.get("scenes", SCENES)) != SCENES:
        raise ValueError("This experiment uses exactly the two authorized scenes")
    if job.get("kind", "gpu") not in {"cpu", "gpu"}:
        raise ValueError("Job kind must be cpu or gpu")
    if bool(job.get("argv")) == bool(job.get("python_args")):
        raise ValueError("Provide exactly one of argv and python_args")
    if not str(job.get("purpose", "")).strip():
        raise ValueError("A concrete stage purpose is required")


def run_job(job, sudo_password=None):
    validate_job(job)
    mode = job.get("mode", "host")
    if mode not in {"host", "dev2"}:
        raise ValueError("Runtime mode must be host or dev2")
    ledger_path = HOST_LEDGER if mode == "host" else CONTAINER_LEDGER
    if not ledger_path.is_file():
        raise FileNotFoundError(f"Original cumulative ledger unavailable: {ledger_path}")
    ledger = CategoryLedger(ledger_path, VERSION)
    previous = [a for a in ledger.status()["attempts"] if a["task_id"] == job["id"]]
    recovery_reason = job.get("recovery_reason")
    if previous and (not recovery_reason or previous[-1].get("recovery_reason") == recovery_reason):
        raise RuntimeError("Prior attempt exists; inspect it before one explicitly explained recovery")
    code_root = str(Path(job["code_root"]).resolve())
    if mode == 'host' and not sudo_password:
        raise RuntimeError('Host ownership inspection requires the controller authentication input')
    cwd = str(Path(job.get("cwd", code_root)).resolve())
    gpu_count = 1 if job.get("kind", "gpu") == "gpu" else 0
    env = {
        "CUDA_VISIBLE_DEVICES": "0" if gpu_count else "",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
        "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": os.pathsep.join([code_root, os.environ.get("PYTHONPATH", "")]),
    }
    env.update({str(k): str(v) for k, v in job.get("env", {}).items()})
    if env["CUDA_VISIBLE_DEVICES"] != ("0" if gpu_count else ""):
        raise ValueError("Stage cannot override its assigned GPU visibility")
    argv = list(job["argv"]) if job.get("argv") else [sys.executable, *job["python_args"]]
    spec = {
        "experiment_version": VERSION, "kind": "gpu" if gpu_count else "cpu",
        "argv": argv, "cwd": cwd, "env": env, "elapsed_time_limit": None,
        "purpose": job["purpose"], "physical_training_scenes": [],
        "evaluation_scenes": sorted(SCENES), "runtime_mode": mode,
    }

    def gate(_):
        for name in job.get("required_inputs", []):
            if not Path(name).exists():
                raise FileNotFoundError(name)
        return {"authorization": AUTHORIZATION, "inputs": job.get("required_inputs", [])}

    directory = OUTPUT / "jobs"
    directory.mkdir(parents=True, exist_ok=True)
    attempt_name = job["id"] + (f"-attempt-{len(previous) + 1}" if previous else "")
    def host_cleanup(child, token, grace):
        bootstrap = ('import runpy,sys;sys.path.insert(0,' + repr(code_root) + ');'
                     "runpy.run_module('experiments.category_relations.cleanup',run_name='__main__')")
        result = subprocess.run(['sudo', '-S', '-p', '', sys.executable, '-c', bootstrap,
            '--child-json', json.dumps(child), '--token', token, '--grace', str(grace)],
            input=sudo_password, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return json.loads(result.stdout)
    result = run_supervised_task(
        ledger, job["id"], spec=spec, argv=argv, cwd=cwd, env=env,
        attempt_dir=directory / attempt_name, gpu_count=gpu_count,
        recovery_reason=recovery_reason, gate_validator=gate, poll_seconds=1,
        linux_cleanup=host_cleanup if mode == 'host' else None,
    )
    # Preserve the original supervisor receipt and expose a small controller result.
    summary = {key: result.get(key) for key in (
        "task_id", "lease_id", "status", "process_complete", "returncode", "reason", "receipt",
    )}
    temporary = directory / (job["id"] + ".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(directory / (job["id"] + ".json"))
    print(json.dumps(summary), flush=True)
    return 0 if result["process_complete"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument('--sudo-password-stdin', action='store_true')
    args = parser.parse_args()
    password = sys.stdin.buffer.readline() if args.sudo_password_stdin else None
    return run_job(json.loads(args.job.read_text(encoding="utf-8")), password)


if __name__ == "__main__":
    raise SystemExit(main())
