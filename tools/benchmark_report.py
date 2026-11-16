"""Aggregate Tail3DGS benchmark A0 evaluations and target support.

Reads eval_<sid>_a0.json files produced by scannetpp_eval.py, plus GT/PLY support
for each scene.  Outputs a split-aware JSON/table; missing scenes are reported,
never silently dropped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_W = Path("/mnt/data/3dgs-research/project/work/scale")
SCENE_ROOTS = {
    "8e6ff28354": DEFAULT_W / "outputs/scannetpp/prepared_small/scenes/8e6ff28354",
}
TARGETS = {"cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can"}


def scene_root(args, sid: str) -> Path:
    return SCENE_ROOTS.get(sid, args.root / "prepared/scenes/scenes" / sid)


def target_support(args, sid: str) -> list[dict]:
    from plyfile import PlyData
    from scipy.spatial import cKDTree

    gt = args.root / "gt_raw" / f"{sid}.npz"
    summary = args.root / "gt_raw" / f"{sid}.json"
    if not (gt.is_file() and summary.is_file()):
        return []
    payload = json.loads(summary.read_text(encoding="utf-8"))
    classes = payload.get("instance_classes") or []
    root = scene_root(args, sid)
    ply = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    if not ply.is_file():
        return []
    vertex = PlyData.read(str(ply))["vertex"]
    xyz = np.stack([np.asarray(vertex[axis]) for axis in ("x", "y", "z")], axis=1)
    coords = np.load(gt)["coords"]
    instances = np.load(gt)["instance"]
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.zeros(len(xyz), dtype=np.int64)
    truth[mapped] = instances[np.where(mapped, nearest, 0)[mapped]]
    rows = []
    for instance in np.unique(instances):
        if instance <= 0 or instance - 1 >= len(classes):
            continue
        name = str(classes[instance - 1]).lower()
        if name not in TARGETS:
            continue
        rows.append({"instance": int(instance), "class": name,
                     "support": int((truth == instance).sum())})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_W / "outputs/benchmark")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/benchmark/tail3dgs_v1.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split = {scene: "dev" for scene in manifest["split"]["dev"]}
    split.update({scene: "holdout" for scene in manifest["split"]["holdout"]})
    rows = []
    for scene in manifest["split"]["dev"] + manifest["split"]["holdout"]:
        path = args.root / f"eval_{scene}_a0.json"
        eval_row = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        support = target_support(args, scene)
        rows.append({"scene": scene, "split": split[scene], "eval": eval_row,
                     "targets": support,
                     "target_support_median": float(np.median([r["support"] for r in support]))
                     if support else None})
    for key in ("dev", "holdout", "all"):
        chosen = [row for row in rows if key == "all" or row["split"] == key]
        evaluated = [row["eval"] for row in chosen if row["eval"]]
        total = {"gt": 0, "hit": 0, "absorbed": 0, "missed": 0, "unrepresented": 0}
        for result in evaluated:
            for field in total:
                total[field] += int(result["total"].get(field, 0))
        total["scenes_evaluated"] = len(evaluated)
        total["scenes_planned"] = len(chosen)
        total["hit_rate"] = round(total["hit"] / max(total["gt"], 1), 4)
        print(key, json.dumps(total, ensure_ascii=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
