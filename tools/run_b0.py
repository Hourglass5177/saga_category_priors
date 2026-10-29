"""Run the teacher baseline (B0) post-process over a fixed scene list.

Only ``postprocess.py`` is executed: masks, labels, mask scales, contrastive
features and the scale gate already exist per scene. Each scene writes
``output.json`` and a stage trace so the long-tail analysis can read every level
of the pipeline without re-running it.

    python tools/run_b0.py --base /mnt/data/.../data/scannet-saga \
        --output /mnt/data/.../outputs/b0-20261029 --state /mnt/data/.../b0.state.json

The runner is resumable: a scene is skipped when its trace and output exist.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SAGA = Path(__file__).resolve().parents[1]
STAGES = ("masks", "mask_scales", "contrastive_feature_point_cloud.ply", "scale_gate.pt")


def scene_inputs(root: Path) -> dict[str, Path]:
    return {
        "images_path": root / "fastRecon/dense/sparse/0/images",
        "sparse_path": root / "fastRecon/dense/sparse/0",
        "masks_path": root / "saga/masks",
        "labels_path": root / "saga/labels",
        "label_features_path": root / "saga/labels/label_features.pt",
        "mask_scales_path": root / "saga/mask_scales",
        "point_cloud_path": root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply",
        "contrastive_feature_point_cloud_path": root / "saga/contrastive_feature_point_cloud.ply",
        "scale_gate_path": root / "saga/scale_gate.pt",
    }


def missing(root: Path) -> list[str]:
    return [name for name, path in scene_inputs(root).items()
            if not (path.is_file() or path.is_dir())]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True,
                        help="directory holding <scene>/fastRecon, <scene>/saga, ...")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, default=SAGA / "configs/baseline/phase1-scenes.json")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--only", nargs="+", help="run these scenes instead of the full list")
    parser.add_argument("--force", action="store_true", help="re-run scenes that already finished")
    parser.add_argument("--postprocess", default=None,
                        help="postprocess entry point, default postprocess.py; use "
                             "tools/postprocess_tail.py for a variant")
    parser.add_argument("--extra", default="",
                        help="extra arguments forwarded to the postprocess entry point, "
                             "as one quoted string (e.g. \"--tail-branch size\")")
    args = parser.parse_args()

    plan = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    scenes = args.only or plan
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"done": []}
    done = set(state["done"])
    failures = []

    for index, scene in enumerate(scenes, 1):
        root = args.base / scene
        if scene in done and not args.force:
            print(f"[{index}/{len(scenes)}] {scene} 已完成，跳过", flush=True)
            continue
        gaps = missing(root)
        if gaps:
            print(f"[{index}/{len(scenes)}] {scene} 缺输入: {', '.join(gaps)}", flush=True)
            failures.append(dict(scene=scene, reason="missing_inputs", detail=gaps))
            continue
        folder = args.output / scene
        folder.mkdir(parents=True, exist_ok=True)
        inputs = scene_inputs(root)
        entry = Path(args.postprocess) if args.postprocess else SAGA / "postprocess.py"
        if not entry.is_absolute():
            entry = SAGA / entry
        command = [args.python, str(entry),
                   "--progress_path", str(folder / "progress.txt"),
                   "--json_path", str(folder / "output.json"),
                   "--stage_trace_path", str(folder / "stage_trace.npz"),
                   "--sh_degree", "0", "--feature_dim", "32"] + str(args.extra).split()
        for name, path in inputs.items():
            command += [f"--{name}", str(path)]
        began = time.monotonic()
        print(f"[{index}/{len(scenes)}] {scene} 开始", flush=True)
        log = folder / "postprocess.log"
        with log.open("w") as handle:
            result = subprocess.run(command, cwd=SAGA, stdout=handle, stderr=subprocess.STDOUT)
        row = dict(scene=scene, seconds=round(time.monotonic() - began, 1),
                   returncode=result.returncode, log=str(log))
        if result.returncode or not (folder / "output.json").is_file():
            failures.append(row)
            print(f"    失败，见 {log}", flush=True)
            continue
        done.add(scene)
        state.update(done=sorted(done), updated=time.time())
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"    完成 {row['seconds']}s", flush=True)

    summary = dict(base=str(args.base), output=str(args.output), scenes=len(scenes),
                   done=len(done), failures=failures)
    complete = len(done) == len(scenes) and not failures
    name = "summary.json" if complete else "summary-partial.json"
    (args.output / name).write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
