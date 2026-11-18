#!/usr/bin/env python3
"""Run the archived multi-view CLIP namer on lab pre-filter candidates.

This is an adapter, not a new CLIP implementation.  It builds a temporary scene
root (with a scene_point_cloud.ply alias), writes a candidate prediction, and
invokes tools/clip_name.py --mode candidate without reading lab GT.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--min-pixels", type=int, default=20)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    lab = args.lab_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    candidates = ledger["candidates"] if "candidates" in ledger else ledger

    work = Path(tempfile.mkdtemp(prefix="lab-clip-"))
    scene_root = work / "lab"
    pred_root = work / "predictions" / "lab"
    scene_root.mkdir(parents=True)
    pred_root.mkdir(parents=True)
    (scene_root / "fastRecon").symlink_to(lab / "fastRecon", target_is_directory=True)
    (scene_root / "saga").symlink_to(lab / "saga", target_is_directory=True)
    model_dir = scene_root / "output_models/point_cloud/iteration_30000"
    model_dir.mkdir(parents=True)
    (model_dir / "scene_point_cloud.ply").symlink_to(
        lab / "output_models/point_cloud/iteration_30000/point_cloud.ply"
    )

    # Candidate labels are a temporary prediction, not a modified lab output.
    baseline_path = lab / "saga/output.json"
    point_count = len(json.loads(baseline_path.read_text(encoding="utf-8"))["point_labels"])
    point_labels = [-1] * point_count
    instances = {}
    for c in candidates:
        cid = int(c["candidate_id"])
        if len(c.get("point_indices", [])) < args.min_support:
            continue
        for i in c["point_indices"]:
            if 0 <= int(i) < point_count:
                point_labels[int(i)] = cid
        instances[str(cid)] = {"class": str(c.get("class", "")), "source": "candidate_ledger"}
    payload = {"point_labels": point_labels, "instances": instances}
    (pred_root / "output.json").write_text(json.dumps(payload), encoding="utf-8")
    scenes = work / "scenes.json"
    scenes.write_text(json.dumps({"scenes": ["lab"]}), encoding="utf-8")

    clip_out = output / "clip_naming.json"
    cmd = [
        args.python, str(REPO / "tools/clip_name.py"),
        "--mode", "candidate",
        "--predictions", str(work / "predictions"),
        "--scenes", str(scenes),
        "--saga-root", str(work),
        "--min-support", str(args.min_support),
        "--min-pixels", str(args.min_pixels),
        "--views", str(args.views),
        "--iso",
        "--save-scores",
        "--output", str(clip_out),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, cwd=REPO, env=env)
    if proc.returncode != 0:
        print(f"clip_name failed rc={proc.returncode}", file=sys.stderr)
        return proc.returncode
    if not clip_out.is_file():
        raise SystemExit("clip_name did not write output")
    print(f"wrote {clip_out}")
    if not args.keep_temp:
        shutil.rmtree(work, ignore_errors=True)
    else:
        print(f"temp kept: {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
