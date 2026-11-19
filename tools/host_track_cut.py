#!/usr/bin/env python3
"""Track-level per-host 2D-seeded cut.

Implements the MaskClustering idea on top of the existing per-frame candidates:
a point-in-mask matrix over host points, cross-frame positive-member overlap and
centroid proximity, then one classifier/GraphCut per track.  No GT seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.host_candidate_cut import (
    TARGET_CLASSES,
    camera_mask_map,
    collect_candidates,
    cut_host,
    fit_direction,
    load_features,
    load_xyz,
)


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    return len(sa & sb) / max(len(sa | sb), 1)


def cluster_tracks(candidates, xyz, jaccard_threshold=0.35,
                   centroid_threshold=0.15, min_overlap_centroid=0.10):
    parent = list(range(len(candidates)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cent = [xyz[c["positive"]].mean(0) for c in candidates]
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            if candidates[i]["frame"] == candidates[j]["frame"]:
                continue
            overlap = _jaccard(candidates[i]["positive"], candidates[j]["positive"])
            dist = float(np.linalg.norm(cent[i] - cent[j]))
            if overlap >= jaccard_threshold:
                union(i, j)
            elif dist <= centroid_threshold and overlap >= min_overlap_centroid:
                union(i, j)
    groups = {}
    for index, cand in enumerate(candidates):
        groups.setdefault(find(index), []).append(cand)
    tracks = []
    for index, members in groups.items():
        positives = np.unique(np.concatenate([m["positive"] for m in members]))
        negatives = np.unique(np.concatenate([m["negative"] for m in members]))
        frames = sorted({m["frame"] for m in members})
        tracks.append({
            "track_id": len(tracks),
            "members": members,
            "positive": positives,
            "negative": negatives,
            "frames": frames,
            "support": int(len(positives)),
            "centroid": [round(float(v), 4) for v in xyz[positives].mean(0)],
            "extent_m": round(float(np.linalg.norm(xyz[positives].max(0) - xyz[positives].min(0))), 4),
        })
    return tracks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--max-candidates", type=int, default=200)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from category_priors.evaluator import load_ground_truth_npz
    from postprocess import _load_cameras
    from scipy.spatial import cKDTree
    from tools.recovery_core import largest_component
    from tools.tail_recovery import build_args

    root = args.scene_root.resolve()
    xyz = load_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    features = load_features(root / args.features)
    labels = np.asarray(json.loads((args.predictions / "output.json").read_text())["point_labels"], dtype=np.int64)
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    summary = json.loads((args.gt / f"{args.scene}.json").read_text())
    classes = [str(c).lower() for c in summary.get("instance_classes", [])]
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]

    targets = []
    for inst in np.unique(truth):
        if inst <= 0 or inst - 1 >= len(classes) or classes[inst - 1] not in TARGET_CLASSES:
            continue
        own = np.flatnonzero(truth == inst)
        if len(own) < 20:
            continue
        values, counts = np.unique(labels[own], return_counts=True)
        host = int(values[np.argmax(counts)])
        if host < 0:
            continue
        cover = float(np.count_nonzero(labels[own] == host) / len(own))
        if cover < 0.5:
            continue
        preds = np.unique(labels[own][labels[own] >= 0])
        best = 0.0
        for pred in preds:
            p = labels == pred
            inter = np.count_nonzero(p & (truth == inst))
            best = max(best, inter / max(np.count_nonzero(p | (truth == inst)), 1))
        if best < 0.25:
            targets.append({"instance": int(inst), "class": classes[inst - 1], "host": host, "own": len(own)})
    by_host = {}
    for target in targets:
        by_host.setdefault(target["host"], []).append(target)

    cameras = _load_cameras(build_args(root))
    selected = camera_mask_map(cameras, args.masks, args.frames)
    tracks_out = []
    for host, host_targets in by_host.items():
        host_points = np.flatnonzero(labels == host)
        candidates = collect_candidates(xyz, host_points, selected, args.max_candidates)
        tracks = cluster_tracks(candidates, xyz)
        print(f"host {host}: {len(candidates)} candidates -> {len(tracks)} tracks", flush=True)
        for track in tracks:
            model, scaler, auc = fit_direction(features, track["positive"], track["negative"])
            selected_host, _ = cut_host(xyz, features, host_points, track["positive"], track["negative"], model, scaler)
            if len(selected_host) < 3:
                continue
            selected_host = selected_host[np.isin(selected_host, host_points)]
            local = largest_component(xyz[selected_host], np.arange(len(selected_host)), voxel=0.02)
            comp = selected_host[local]
            pred = np.zeros(len(xyz), dtype=bool); pred[comp] = True
            best_target, best_iou = None, 0.0
            for target in host_targets:
                own = truth == int(target["instance"])
                inter = np.count_nonzero(pred & own)
                union = np.count_nonzero(pred | own)
                iou = inter / max(union, 1)
                if iou > best_iou:
                    best_iou, best_target = float(iou), target
            matched = truth == int(best_target["instance"]) if best_target else np.zeros(len(xyz), bool)
            host_other = host_points[~matched[host_points]]
            damage = int(np.count_nonzero(pred[host_other])) / max(len(host_other), 1)
            tracks_out.append({
                "track_id": len(tracks_out), "host": host,
                "frames": track["frames"], "frames_count": len(track["frames"]),
                "support": track["support"], "seed_auc": round(float(auc), 4),
                "centroid": track["centroid"], "extent_m": track["extent_m"],
                "cut_points": int(len(comp)),
                "best_target": best_target["instance"] if best_target else None,
                "iou": round(best_iou, 4), "damage": round(float(damage), 4),
            })
    best_by_target = {}
    for row in tracks_out:
        target = row["best_target"]
        if target is None:
            continue
        if target not in best_by_target or row["iou"] > best_by_target[target]["iou"]:
            best_by_target[target] = row
    hits = [int(t) for t, row in best_by_target.items() if row["iou"] >= 0.25 and row["damage"] <= 0.05]
    payload = {
        "scene": args.scene, "targets": len(targets), "tracks": len(tracks_out),
        "per_target_best": best_by_target, "hits": sorted(hits), "hits_count": len(hits),
        "rows": tracks_out,
        "note": "track-level; GT only target list/eval; seeds/cuts no GT",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"targets": len(targets), "tracks": len(tracks_out), "hits": sorted(hits)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
