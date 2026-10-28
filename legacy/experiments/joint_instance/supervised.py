"""Run authorized joint-instance jobs with usage accounting and no time cutoff."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from category_priors.object_verification.study import StudyLedger
from category_priors.object_verification.supervisor import run_supervised_task


VERSION = "dev2-object-scope-v2-20260909"
PREFIX = "joint-instance-20261015-"
SCANNETPP_PREFIX = "joint-instance-scannetpp-20261017-"
REPAIR_PREFIX = "joint-instance-backbone-repair-20261017-"


class PilotLedger(StudyLedger):
    """Keep cumulative accounting; the user removed elapsed-time limits."""
    def start_attempt(self, task_id, **kwargs):
        return super().start_attempt(task_id, enforce_gpu_budget=False, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    scannetpp = str(job["id"]).startswith(SCANNETPP_PREFIX)
    repair = str(job["id"]).startswith(REPAIR_PREFIX)
    root = (Path("/mnt/data/3dgs-research/outputs/joint-instance-backbone-repair-20261017") if repair else
            Path("/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017") if scannetpp
            else Path("/saga-validation/joint-instance"))
    ledger = PilotLedger("/root/autodl-tmp/saga/artifacts/dev2-object-scope-v2-20260909/study-ledger.jsonl", VERSION)
    if not str(job["id"]).startswith(PREFIX) and not scannetpp and not repair:
        raise ValueError("Job must belong to the explicitly approved pilot")
    if scannetpp and (not job.get("training_scenes") or
            not set(job["training_scenes"]).issubset({"00777c41d4", "00a231a370"})):
        raise ValueError("ScanNet++ GPU pilot is limited to the two authorized official training scenes")
    if repair and set(job.get("training_scenes", [])) != {"scene0191_00", "scene0119_00"}:
        raise ValueError("Backbone repair requires exactly the two authorized training scenes")
    (root / "jobs").mkdir(parents=True, exist_ok=True)
    for path in job.get("required_inputs", []):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    env = dict(CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               PYTHONPATH=":".join(["/saga-runtime/joint-instance", os.environ.get("PYTHONPATH", "")]),
               PYTHONUNBUFFERED="1")
    spec = dict(experiment_version=VERSION, kind="gpu", argv=job["argv"], cwd=job["cwd"], env=env,
                elapsed_time_limit=None,
                purpose=job["purpose"], physical_training_scenes=job.get("training_scenes", []))
    previous = [a for a in ledger.status()["attempts"] if a["task_id"] == job["id"]]
    attempt_name = job["id"] if not previous else job["id"] + "-attempt-" + str(len(previous) + 1)
    result = run_supervised_task(ledger, job["id"], spec=spec, argv=job["argv"], cwd=job["cwd"],
        attempt_dir=root/"jobs"/attempt_name, env=env, poll_seconds=1,
        recovery_reason=job.get("recovery_reason"),
        gate_validator=lambda _: {"authorization": (
            "2026-10-17 user explicitly approved common-backbone A/B repair: two official training scenes, common generic step1000 initialization, fresh optimizers, 200 new steps per arm; resource probes excluded; no evaluation GT; preserve old results; maximum two diagnosed recoveries"
            if repair else
            "2026-10-16 user authorized two-scene shared ScanNet++ reconstruction, evidence and learning validation; shared sources read-only; original ledger and no arbitrary time cutoff"
            if scannetpp else "2026-10-15 user authorized autonomous GPU use and removed arbitrary elapsed-time limits"),
                                  "inputs": job.get("required_inputs", [])})
    (root/"jobs"/(job["id"]+".json")).write_text(json.dumps(result, indent=2))
    print(json.dumps({key: result.get(key) for key in ("status", "returncode", "process_complete", "reason")}))
    return 0 if result["process_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
