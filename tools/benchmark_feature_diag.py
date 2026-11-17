"""Target-vs-host feature separability on the Tail3DGS Real split.

Reads the frozen 32-D SAGA features and the A0 prediction labels.  For each GT
target, the host is the predicted instance covering most of its Gaussians; the
tool reports cohesion/separation/margin/AUC of cosine-to-target-mean.  No model
is trained and no GT enters candidate construction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_W = Path("/mnt/data/3dgs-research/project/work/scale")
TARGET = {"cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can"}
SPECIAL = {"8e6ff28354": DEFAULT_W / "outputs/scannetpp/prepared_small/scenes/8e6ff28354"}


def scene_root(args, sid: str) -> Path:
    return SPECIAL.get(sid, args.root / "prepared/scenes/scenes" / sid)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_W / "outputs/benchmark")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/benchmark/tail3dgs_v1.json")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_W / "outputs/benchmark/preds/a0")
    parser.add_argument("--gt", type=Path, default=DEFAULT_W / "outputs/benchmark/gt_raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree
    from sklearn.metrics import roc_auc_score

    import sys
    sys.path.insert(0, str(ROOT))
    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    scenes = manifest["split"]["dev"] + manifest["split"]["holdout"]
    rng = np.random.default_rng(0)
    rows = []
    for sid in scenes:
        root = scene_root(args, sid)
        features = read_ply_features(root / "saga/contrastive_feature_point_cloud.ply", FEATURE_PREFIX)
        features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
        xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        coords, ground = load_ground_truth_npz(args.gt / f"{sid}.npz", sid)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        summary = json.loads((args.gt / f"{sid}.json").read_text(encoding="utf-8"))
        classes = summary.get("instance_classes") or []
        labels = np.asarray(json.loads((args.predictions / sid / "output.json").read_text(encoding="utf-8"))
                            ["point_labels"], dtype=np.int64)
        for instance in np.unique(truth):
            if instance <= 0 or instance - 1 >= len(classes):
                continue
            name = str(classes[instance - 1]).lower()
            if name not in TARGET:
                continue
            own = np.flatnonzero(truth == instance)
            if len(own) < 20:
                continue
            values, counts = np.unique(labels[own], return_counts=True)
            host = int(values[np.argmax(counts)])
            host_points = np.flatnonzero(labels == host)
            if host < 0 or len(host_points) < 20 or np.array_equal(host_points, own):
                continue
            mine = features[rng.choice(own, size=min(256, len(own)), replace=False)]
            theirs = features[rng.choice(host_points, size=min(256, len(host_points)), replace=False)]
            mean = mine.mean(axis=0)
            mean = mean / max(np.linalg.norm(mean), 1e-8)
            mine_scores = mine @ mean
            theirs_scores = theirs @ mean
            auc = float(roc_auc_score(np.concatenate([np.ones(len(mine)), np.zeros(len(theirs))]),
                                      np.concatenate([mine_scores, theirs_scores])))
            rows.append({"scene": sid, "instance": int(instance), "class": name,
                         "support": int(len(own)), "host": host, "host_support": int(len(host_points)),
                         "cohesion": round(float(mine_scores.mean()), 4),
                         "separation": round(float(theirs_scores.mean()), 4),
                         "margin": round(float(mine_scores.mean() - theirs_scores.mean()), 4),
                         "auc": round(auc, 4)})
    aucs = [r["auc"] for r in rows]
    payload = {"targets": len(rows), "auc_median": round(float(np.median(aucs)), 4) if rows else None,
               "targets_auc_ge_065": sum(1 for v in aucs if v >= 0.65),
               "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("targets", "auc_median", "targets_auc_ge_065")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
