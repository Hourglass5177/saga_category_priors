"""Export every scene's instances as a flat candidate table for offline triage.

The size-conditioned branch produced far more candidates than instances: 64 per
scene against the baseline's 11. Before changing anything else, the candidates
have to be inspected, merged and scored *without* re-running the GPU pipeline, so
this tool freezes them into one array file per scene.

Each candidate records where it came from. ``stage_trace.json`` keeps the branch's
own raw-id to class table and the raw-to-exported id map, so a candidate that came
from the class-conditioned branch is distinguishable from a global HDBSCAN cluster.

    python tools/candidate_pool.py --predictions outputs/tail-A2 --output outputs/pools \
        --scenes configs/baseline/phase1-scenes.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load_scene(folder: Path):
    prediction = json.loads((folder / "output.json").read_text(encoding="utf-8"))
    labels = np.asarray(prediction["point_labels"], dtype=np.int64)
    instances = {int(key): value for key, value in prediction["instances"].items()}

    trace_path = folder / "stage_trace.json"
    branch_classes, raw_of_export = {}, {}
    if trace_path.is_file():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        branch_classes = {int(key): value for key, value in trace.get("branch_instance_classes", {}).items()}
        raw_of_export = {int(value): int(key) for key, value in trace.get("export_id_by_raw", {}).items()}

    ids, classes, origins, scores, corners, sizes = [], [], [], [], [], []
    for instance_id in sorted(instances):
        record = instances[instance_id]
        raw = raw_of_export.get(instance_id)
        origin = "branch" if raw in branch_classes else "global"
        ids.append(instance_id)
        classes.append(str(record.get("class")))
        origins.append(origin)
        scores.append(float(record.get("score", 0.0)))
        corners.append(np.asarray(record.get("bbox", np.zeros(24)), dtype=np.float64).reshape(-1))
        sizes.append(int((labels == instance_id).sum()))
    return labels, ids, classes, origins, scores, corners, sizes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for scene in scenes:
        folder = args.predictions / scene
        if not (folder / "output.json").is_file():
            continue
        labels, ids, classes, origins, scores, corners, sizes = load_scene(folder)
        np.savez_compressed(
            args.output / f"{scene}.npz",
            labels=labels,
            ids=np.asarray(ids, dtype=np.int64),
            bbox=np.asarray(corners, dtype=np.float64) if corners else np.zeros((0, 24)),
            score=np.asarray(scores, dtype=np.float64),
            size=np.asarray(sizes, dtype=np.int64),
            klass=np.asarray(classes, dtype=object),
            origin=np.asarray(origins, dtype=object),
        )
        by_class = Counter(classes)
        summary.append({"scene": scene, "instances": len(ids),
                        "branch": origins.count("branch"),
                        "global": origins.count("global"),
                        "top_classes": dict(by_class.most_common(5))})
        print(f"{scene}: {len(ids)} instances ({origins.count('branch')} branch)", flush=True)

    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(row["instances"] for row in summary)
    branch = sum(row["branch"] for row in summary)
    print(json.dumps({"scenes": len(summary), "instances": total, "branch": branch,
                      "median_per_scene": float(np.median([row["instances"] for row in summary]))
                      if summary else 0.0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
