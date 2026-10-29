"""Add the branch's candidates to a clean B0 prediction, never touching it.

The in-pipeline experiment let the branch overwrite points the global clustering
had already claimed, which made the "the branch loses 40 GT instances" number
uninterpretable. This tool removes that coupling entirely and answers one
question: **given B0 exactly as it is, how much does the branch add?**

It reads the branch's raw per-Gaussian labels from an earlier run's stage trace
(``other_class_candidates``) and B0's prediction, then:

* keeps a branch candidate only where B0 left the Gaussian as background;
* drops it when it overlaps an existing B0 instance by more than ``--overlap``;
* appends the survivors as new instance ids.

    python tools/add_branch_candidates.py --b0 outputs/b0-20261029 \
        --trace outputs/tail-A2 --output outputs/b0-plus-branch --scenes scenes20.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def overlap(left: np.ndarray, right: np.ndarray) -> float:
    if not len(left) or not len(right):
        return 0.0
    return len(np.intersect1d(left, right)) / len(np.union1d(left, right))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--b0", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True,
                        help="run directory holding <scene>/stage_trace.npz and .json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--min-points", type=int, default=5)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for scene in scenes:
        base_path = args.b0 / scene / "output.json"
        trace_npz = args.trace / scene / "stage_trace.npz"
        trace_json = args.trace / scene / "stage_trace.json"
        if not (base_path.is_file() and trace_npz.is_file() and trace_json.is_file()):
            continue
        base = json.loads(base_path.read_text(encoding="utf-8"))
        labels = np.asarray(base["point_labels"], dtype=np.int64)
        instances = {int(key): value for key, value in base["instances"].items()}
        existing = {key: np.flatnonzero(labels == key) for key in instances}

        trace = np.load(trace_npz)
        candidates = np.asarray(trace["other_class_candidates"], dtype=np.int64)
        before_merge = np.asarray(trace["branch_class_before_merge"], dtype=np.int64)
        meta = json.loads(trace_json.read_text(encoding="utf-8"))
        branch_class = {int(key): value for key, value in meta.get("branch_instance_classes", {}).items()}

        new_labels = labels.copy()
        added, dropped_overlap, dropped_empty = 0, 0, 0
        next_id = max(instances, default=-1) + 1
        for local in sorted(set(int(v) for v in np.unique(candidates) if v >= 0)):
            raw = np.flatnonzero(candidates == local)
            if not len(raw):
                continue
            merged = np.unique(before_merge[raw])
            merged = merged[merged >= 0]
            if not len(merged):
                continue
            class_name = branch_class.get(int(merged[0]))
            if class_name is None:
                continue
            if any(overlap(raw, value) > args.overlap for value in existing.values()):
                dropped_overlap += 1
                continue
            free = raw[labels[raw] == -1]
            if len(free) < args.min_points:
                dropped_empty += 1
                continue
            new_labels[free] = next_id
            corners = base["instances"].get(str(labels[free[0]]), {}).get("bbox")
            instances[next_id] = {"bbox": corners if corners else [0.0] * 24,
                                  "class": class_name, "score": 0.3}
            next_id += 1
            added += 1

        payload = dict(base)
        payload["point_labels"] = new_labels.tolist()
        payload["instances"] = {str(key): value for key, value in instances.items()}
        folder = args.output / scene
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "output.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        summary.append({"scene": scene, "b0": len(base["instances"]), "added": added,
                        "dropped_overlap": dropped_overlap, "dropped_empty": dropped_empty})
        print(f"{scene}: b0={len(base['instances'])} +{added} "
              f"(overlap {dropped_overlap}, empty {dropped_empty})", flush=True)

    (args.output / "add-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scenes": len(summary),
                      "added": sum(row["added"] for row in summary),
                      "dropped_overlap": sum(row["dropped_overlap"] for row in summary),
                      "dropped_empty": sum(row["dropped_empty"] for row in summary)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
