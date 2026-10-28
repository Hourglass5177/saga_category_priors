"""Run mask-driven recovery over a scene list, resumable.

    python tools/run_recovery.py --base /root/autodl-tmp/saga/data/scannet-saga \
        --output /root/autodl-tmp/outputs/recovery --python <env>/bin/python \
        --mode category --priors configs/baseline/metric-priors-train.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SAGA = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, default=SAGA / "configs/baseline/phase1-scenes.json")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--mode", choices=("generic", "category"), default="category")
    parser.add_argument("--priors", type=Path)
    parser.add_argument("--max-masks", type=int, default=0)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    scenes = args.only or json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "state.json"
    state = (json.loads(state_path.read_text(encoding="utf-8"))
             if state_path.exists() else {"done": [], "mode": args.mode})
    done = set(state["done"])
    failures = []

    for index, scene in enumerate(scenes, 1):
        destination = args.output / f"{scene}.json"
        if scene in done and destination.is_file() and not args.force:
            print(f"[{index}/{len(scenes)}] {scene} 已完成", flush=True)
            continue
        command = [args.python, str(SAGA / "tools/tail_recovery.py"),
                   "--scene", scene, "--saga-root", str(args.base),
                   "--output", str(destination), "--mode", args.mode]
        if args.priors:
            command += ["--priors", str(args.priors)]
        if args.max_masks:
            command += ["--max-masks", str(args.max_masks)]
        began = time.monotonic()
        log = args.output / f"{scene}.log"
        with log.open("w") as handle:
            code = subprocess.run(command, cwd=SAGA, stdout=handle, stderr=subprocess.STDOUT).returncode
        row = dict(scene=scene, seconds=round(time.monotonic() - began, 1),
                   returncode=code, log=str(log))
        if code or not destination.is_file():
            failures.append(row)
            print(f"    失败，见 {log}", flush=True)
            continue
        done.add(scene)
        state.update(done=sorted(done), mode=args.mode, updated=time.time())
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"    完成 {row['seconds']}s", flush=True)

    complete = len(done) >= len(scenes) and not failures
    summary = dict(base=str(args.base), output=str(args.output), scenes=len(scenes),
                   done=len(done), failures=failures, mode=args.mode)
    name = "summary.json" if complete else "summary-partial.json"
    (args.output / name).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
