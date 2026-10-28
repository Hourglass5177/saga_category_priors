"""Use the existing supervisor and migrated user environment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys

CODE = Path(__file__).resolve().parents[2]
HOST = Path("/home/hust/3dgs-research")
ARCHIVE = HOST / "cloud-root/autodl-tmp/saga"
for path in (
    CODE,
    ARCHIVE / "workspace/object-explanation-corrected-20260919",
    ARCHIVE / "workspace/dev2-object-scope-v2-20260909/cpu-checkpoint-14",
    ARCHIVE / "workspace/saga",
):
    if str(path) not in sys.path:
        sys.path.append(str(path))
sys.path.remove(str(CODE))
sys.path.insert(0, str(CODE))
os.environ["PYTHONPATH"] = os.pathsep.join(sys.path)
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "observe", "fit", "report", "inspect"))
    parser.add_argument("--scene", default="all")
    parser.add_argument("--supervised", action="store_true")
    parser.add_argument("--recovery-reason")
    args = parser.parse_args()
    if not args.supervised:
        sys.argv = ["observation_correction", args.stage, "--scene", args.scene]
        runpy.run_module("experiments.observation_correction.run", run_name="__main__")
        return 0

    from category_priors.object_verification.study import StudyLedger
    from category_priors.object_verification.supervisor import run_supervised_task
    from experiments.observation_correction.common import OUTPUT, write
    from experiments.observation_correction.process_cleanup import linux_cleanup

    class ExistingLedger(StudyLedger):
        def start_attempt(self, task_id, **kwargs):
            return super().start_attempt(task_id, enforce_gpu_budget=False, **kwargs)

    ledger = ExistingLedger(ARCHIVE / "artifacts/dev2-object-scope-v2-20260909/study-ledger.jsonl",
                            "dev2-object-scope-v2-20260909")
    task = "观察校正-" + args.stage + "-" + args.scene
    attempts = [a for a in ledger.status()["attempts"] if a["task_id"] == task]
    if attempts and attempts[-1]["status"] == "complete":
        print("Already complete:", task)
        return 0
    argv = [sys.executable, str(Path(__file__).resolve()), args.stage, "--scene", args.scene]
    env = dict(CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONPATH=os.environ["PYTHONPATH"],
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    spec = dict(experiment_version="dev2-object-scope-v2-20260909", kind="gpu",
                argv=argv, cwd=str(CODE), env=env, elapsed_time_limit=None,
                purpose="固定观察、少量分割推理与贡献测量；不恢复原训练")
    result = run_supervised_task(
        ledger, task, spec=spec, argv=argv, cwd=CODE, env=env,
        attempt_dir=OUTPUT / "运行" / (task + "-" + str(len(attempts) + 1)),
        recovery_reason=args.recovery_reason, poll_seconds=1,
        linux_cleanup=linux_cleanup,
        gate_validator=lambda _: {"authorization": "用户明确要求实现观察修复与类别校正小试",
                                  "scenes": ["scene0191_00", "scene0119_00",
                                             "scene0378_01", "scene0100_00"]})
    write(OUTPUT / "运行" / (task + ".json"), result)
    print({k: result.get(k) for k in ("status", "returncode", "process_complete")}, flush=True)
    return 0 if result["process_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
