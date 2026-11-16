"""Audit open ScanNet++ scenes and draft the Tail3DGS-Bench v1 manifest.

Only annotations/OBBs are read.  No GT npz is built here; target instance IDs are
assigned later by ``scannetpp_gt.py``.  The output fixes the scene list, target
counts, class distribution, and the scene-level dev/holdout split.

    python tools/benchmark_audit.py --raw-root /mnt/3dgs-archive/scannetpp_raw \
        --output configs/benchmark/tail3dgs_v1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_RAW = Path("/mnt/3dgs-archive/scannetpp_raw")
TARGET_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")
DEFAULT_HOLDOUT = ("4e0b8cbd33", "928c9da20c", "909a9ea5fc", "8e22c48c20", "66ba53719a")


def audit_scene(scene_dir: Path, target: set[str]) -> dict | None:
    anno = scene_dir / "scans" / "segments_anno.json"
    mesh = scene_dir / "scans" / "mesh_aligned_0.05.ply"
    if not (anno.is_file() and mesh.is_file()):
        return None
    payload = json.loads(anno.read_text(encoding="utf-8"))
    groups = payload.get("segGroups", [])
    targets = []
    for group in groups:
        label = str(group.get("label", "")).strip().lower()
        if label not in target:
            continue
        axes = (group.get("obb") or {}).get("axesLengths") or []
        targets.append({
            "annotation_group": int(group["id"]),
            "object_id": group.get("objectId"),
            "class": label,
            "obb_axes": [round(float(value), 5) for value in axes],
            "obb_diagonal": round(float(np.linalg.norm(axes)), 4) if len(axes) == 3 else None,
        })
    return {"sid": scene_dir.name, "groups": len(groups), "targets": targets,
            "target_count": len(targets), "class_counts": dict(Counter(t["class"] for t in targets)),
            "scene_dir": str(scene_dir), "annotation": str(anno), "mesh": str(mesh)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout", nargs="+", default=list(DEFAULT_HOLDOUT))
    parser.add_argument("--exclude", nargs="*", default=["9444b90aaa"],
                        help="scenes failing reconstruction/geometry checks")
    parser.add_argument("--exclude-reason", default="geometric self-check failed (union 0.148 < 0.30)")
    parser.add_argument("--min-targets", type=int, default=1)
    args = parser.parse_args()

    target = set(TARGET_CLASSES)
    data_root = args.raw_root / "data"
    scenes = []
    excluded = []
    for scene_dir in sorted(data_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        audited = audit_scene(scene_dir, target)
        if audited and audited["target_count"] >= args.min_targets:
            if audited["sid"] in set(args.exclude):
                audited["excluded"] = True
                audited["exclude_reason"] = args.exclude_reason
                excluded.append(audited)
            else:
                scenes.append(audited)
    holdout_set = set(args.holdout)
    for scene in scenes:
        scene["split"] = "holdout" if scene["sid"] in holdout_set else "dev"
    leftover = sorted(holdout_set - {scene["sid"] for scene in scenes})
    dev = [scene for scene in scenes if scene["split"] == "dev"]
    holdout = [scene for scene in scenes if scene["split"] == "holdout"]
    class_counts = Counter()
    for scene in scenes:
        class_counts.update(scene["class_counts"])
    payload = {
        "version": "tail3dgs-v1",
        "source": "ScanNet++ v1",
        "raw_root": str(args.raw_root),
        "target_classes": list(TARGET_CLASSES),
        "scenes": scenes,
        "excluded": [{"sid": scene["sid"], "target_count": scene["target_count"],
                      "reason": scene["exclude_reason"]} for scene in excluded],
        "split": {
            "dev": [scene["sid"] for scene in dev],
            "holdout": [scene["sid"] for scene in holdout],
            "missing_holdout": leftover,
        },
        "totals": {
            "scenes": len(scenes),
            "target_instances": int(sum(scene["target_count"] for scene in scenes)),
            "dev_targets": int(sum(scene["target_count"] for scene in dev)),
            "holdout_targets": int(sum(scene["target_count"] for scene in holdout)),
            "class_counts": dict(sorted(class_counts.items())),
        },
        "notes": [
            "scene-level split; no scene may appear in both dev and holdout",
            "target instance IDs are assigned by scannetpp_gt.py, not by annotation_group",
            "only scenes with both segments_anno.json and mesh_aligned_0.05.ply are included",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scenes": len(scenes), "targets": payload["totals"]["target_instances"],
                      "dev": payload["split"]["dev"], "holdout": payload["split"]["holdout"],
                      "class_counts": payload["totals"]["class_counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
