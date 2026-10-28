"""Run the full ScanNet training comparison one matched epoch at a time."""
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


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def freeze_manifests(data, splits, output):
    result = {}
    for name in ("train", "development"):
        expected = splits[name]
        paths = read_json(data / f"{name}-scenes.json")
        records = {read_json(path)["scene_id"]: str(Path(path).resolve()) for path in paths}
        if len(paths) != len(records) or set(records) != set(expected):
            raise ValueError(f"{name} must contain every planned scan exactly once")
        target = output / f"{name}-scenes.json"
        ordered = [records[scene] for scene in expected]
        if target.exists() and read_json(target) != ordered:
            raise ValueError(f"The saved {name} input changed; use a separate run")
        if not target.exists():
            write_json(target, ordered)
        result[name] = target
    if {s.split("_")[0] for s in splits["train"]} & {s.split("_")[0] for s in splits["development"]}:
        raise ValueError("Training and development physical scenes overlap")
    return result


def gpu_idle():
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
    free, activity = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True).strip().split(",")
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    return not processes and int(free) >= 40 * 1024 and int(activity) <= 5 and available >= 24 * 1024**3


def runtime_environment(large, runtime, cuda):
    env = os.environ.copy()
    env.update(read_json(large / "models/instance-formation/environment.json"))
    env.update(CUDA_VISIBLE_DEVICES="0", CUDA_HOME=str(cuda), TORCH_CUDA_ARCH_LIST="8.9",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MAX_JOBS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TORCH_EXTENSIONS_DIR=str(large / "cache/instance-formation/torch-extensions"),
               CC=str(cuda / "bin/x86_64-conda-linux-gnu-cc"),
               CXX=str(cuda / "bin/x86_64-conda-linux-gnu-c++"))
    env["PATH"] = f"{cuda}/bin:{runtime}/bin:" + env["PATH"]
    env["LD_LIBRARY_PATH"] = f"{cuda}/lib64:{cuda}/lib:{cuda}/targets/x86_64-linux/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["CPATH"] = f"{cuda}/targets/x86_64-linux/include:" + env.get("CPATH", "")
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large-root", type=Path, default=Path("/mnt/data/3dgs-research"))
    parser.add_argument("--sources", type=Path, default=Path("/home/hust/3dgs-research/sources/instance-formation"))
    parser.add_argument("--runtime", type=Path, default=Path("/home/hust/3dgs-research/runtime/instance-formation"))
    parser.add_argument("--cuda", type=Path, default=Path("/home/hust/3dgs-research/runtime/cuda-12.8"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "job.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = args.large_root / "outputs/instance-formation"
    splits = read_json(here / "scannet200-splits.json")
    inputs = freeze_manifests(base / "data", splits, args.output)
    bank = base / "shape-bank"
    bank_index = read_json(bank / "index.json")
    if len(bank_index["ids"]) != 10196 or any(not row.get("training_eligible", True) for row in bank_index["metadata"]):
        raise ValueError("The complete training CAD bank is required")
    metric = base / "metric-priors-train.json"
    if not metric.is_file():
        raise FileNotFoundError(metric)
    config = read_json(here / "config.json")
    config.update(supervision="perception", geometry_training=False)
    config_path = args.output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("The saved training configuration changed; use a separate run")
    if not config_path.exists():
        write_json(config_path, config)
    plan = dict(stage="full_data_perception_training", supervision="perception",
                training_scans=len(splits["train"]), development_scans=len(splits["development"]),
                training_physical_scenes=len({s.split("_")[0] for s in splits["train"]}),
                development_physical_scenes=len({s.split("_")[0] for s in splits["development"]}),
                conditions=["generic", "agnostic", "correct"], total_epochs=config["epochs"],
                initialization="original_complete_panst3r_v2_checkpoint_for_each_condition",
                model_selection="development_physical_scene_mean_2d_loss",
                three_dimensional_training=False, genia_feedback=False,
                preceding_diagnostic="same_automatic_object_with_default_GenIA_fitting_budget",
                evaluation_split_used=False)
    write_json(args.output / "plan.json", plan)
    if args.prepare_only:
        print(json.dumps(plan, ensure_ascii=False))
        return
    previous = read_json(args.output / "status.json") if (args.output / "status.json").exists() else {}
    state = dict(pid=os.getpid(), started=time.time(), completed=previous.get("completed", []),
                 stage=plan["stage"], phase="starting")

    def update(phase, **values):
        state.update(phase=phase, updated=time.time(), **values)
        write_json(args.output / "status.json", state)

    env = runtime_environment(args.large_root, args.runtime, args.cuda)
    modes = plan["conditions"]

    def run_job(identity, command, **progress):
        update("waiting_for_idle_gpu", next_job=identity, **progress)
        while True:
            if shutil.disk_usage(args.large_root).free < 32 * 1024**3:
                raise RuntimeError("Less than 32 GiB remains on the active data disk")
            if gpu_idle():
                time.sleep(30)
                if gpu_idle():
                    break
            time.sleep(30)
        logs = args.output / "logs"
        logs.mkdir(exist_ok=True)
        logfile = logs / f"{identity.replace('/', '-')}-{int(time.time())}.log"
        update("running", command=command, log=str(logfile))
        with logfile.open("w") as log:
            subprocess.run(["nice", "-n", "10", *command], cwd=root, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        state["completed"].append(identity)
        update("job_complete")

    try:
        diagnostic = "genia-fit-default-budget"
        if diagnostic not in state["completed"]:
            command = [str(args.runtime / "bin/python"), "-u", str(here / "genia_fit_diagnostic.py"),
                       "--upstreams", str(args.sources), "--models", str(args.large_root / "models/instance-formation"),
                       "--data", str(base / "data"), "--native-prediction", str(base / "runtime-real-panst3r-cpu"),
                       "--output", str(args.output.parent / "genia-fit-default-budget")]
            run_job(diagnostic, command, condition=None, epoch=None)
        for epoch in range(config["epochs"]):
            ordered = modes[epoch % len(modes):] + modes[:epoch % len(modes)]
            for mode in ordered:
                identity = f"epoch-{epoch + 1:03d}/{mode}"
                if identity in state["completed"]:
                    continue
                run = args.output / mode
                command = [str(args.runtime / "bin/python"), "-u", str(here / "train.py"),
                           "--upstreams", str(args.sources),
                           "--pretrained", str(args.large_root / "models/instance-formation/panst3r/panst3r_v2_512_5ds.pth"),
                           "--scenes", str(inputs["train"]), "--development-scenes", str(inputs["development"]),
                           "--config", str(config_path), "--supervision", "perception",
                           "--end-epoch", str(epoch + 1), "--output", str(run)]
                if mode != "generic":
                    command += ["--shape-bank", str(bank), "--metric-priors", str(metric), "--knowledge-mode", mode]
                if (run / "latest.pt").exists():
                    command += ["--resume", str(run / "latest.pt")]
                run_job(identity, command, epoch=epoch + 1, condition=mode)
        update("complete", finished=time.time())
    except Exception as error:
        update("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
