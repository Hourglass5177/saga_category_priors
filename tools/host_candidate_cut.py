#!/usr/bin/env python3
"""Candidate-level per-host 2D-seeded cut.

The per-target version is invalid when one host contains many small targets
(8e6 has 10 books in one shelf host).  This version enumerates 2D-mask candidates
inside each host, learns one direction per candidate, cuts it, and evaluates all
cuts against all targets.  GT is used for target list/evaluation only; seeds and
cuts never read GT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.host_discriminative_cut import (
    TARGET_CLASSES,
    camera_mask_map,
    cut_host,
    fit_direction,
    load_features,
    load_mask_map,
    load_xyz,
    project,
)


def collect_candidates(xyz, host_points, selected, max_candidates=40):
    """Enumerate small 2D mask candidates over one host; no GT."""
    candidates = []
    seen = []
    for camera, path in selected:
        mask = load_mask_map(path)
        if mask is None:
            continue
        host_xyz = xyz[host_points]
        u, v, front = project(camera, host_xyz)
        inside = front & (u >= 0) & (u < camera.image_width) & (v >= 0) & (v < camera.image_height)
        if inside.sum() < 10:
            continue
        uu = u[inside].astype(int)
        vv = v[inside].astype(int)
        values = mask[vv, uu]
        unique, counts = np.unique(values, return_counts=True)
        for mask_id, count in zip(unique, counts):
            mask_id = int(mask_id)
            count = int(count)
            if mask_id < 0 or count < 10:
                continue
            if count > 0.5 * int(inside.sum()):
                continue
            area = int((mask == mask_id).sum())
            if area >= 0.25 * mask.size:
                continue
            hit = inside.copy()
            hit[inside] = values == mask_id
            positive = host_points[hit]
            negative = host_points[inside & ~hit]
            if len(positive) < 10 or len(negative) < 10:
                continue
            # deduplicate by positive membership overlap
            pset = set(int(x) for x in positive)
            duplicate = False
            for other in seen:
                shared = len(pset & other)
                if shared / max(len(pset), 1) >= 0.7:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen.append(pset)
            candidates.append({
                "frame": camera.image_name,
                "mask_id": mask_id,
                "positive": positive,
                "negative": negative,
                "support": int(len(positive)),
                "area": int(area),
            })
            if len(candidates) >= max_candidates:
                return candidates
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--members-dir", type=Path, default=None)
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
            targets.append({"instance": int(inst), "class": classes[inst - 1], "host": host,
                            "own": len(own), "baseline_iou": float(best)})
    if not targets:
        raise SystemExit("no absorbed target")
    cameras = _load_cameras(build_args(root))
    selected = camera_mask_map(cameras, args.masks, args.frames)
    by_host = {}
    for target in targets:
        by_host.setdefault(target["host"], []).append(target)

    if args.members_dir:
        args.members_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for host, host_targets in by_host.items():
        host_points = np.flatnonzero(labels == host)
        cands = collect_candidates(xyz, host_points, selected, args.max_candidates)
        print(f"host {host}: {len(host_points)} points, {len(cands)} candidates", flush=True)
        for index, cand in enumerate(cands):
            model, scaler, auc = fit_direction(features, cand["positive"], cand["negative"])
            selected_host, cut_info = cut_host(
                xyz, features, host_points, cand["positive"], cand["negative"], model, scaler
            )
            if len(selected_host) < 3:
                continue
            selected_host = selected_host[np.isin(selected_host, host_points)]
            local_keep = largest_component(xyz[selected_host], np.arange(len(selected_host)), voxel=0.02)
            comp = selected_host[local_keep]
            pred = np.zeros(len(xyz), dtype=bool)
            pred[comp] = True
            best_target, best_iou = None, 0.0
            for target in host_targets:
                own = truth == int(target["instance"])
                inter = np.count_nonzero(pred & own)
                union = np.count_nonzero(pred | own)
                iou = inter / max(union, 1)
                if iou > best_iou:
                    best_iou, best_target = float(iou), target
            host_non_target = np.setdiff1d(host_points, np.flatnonzero(np.isin(np.arange(len(xyz)), [t["instance"] for t in host_targets])))
            # damage is computed against all host points not in the matched target
            matched = truth == int(best_target["instance"]) if best_target is not None else np.zeros(len(xyz), bool)
            host_other = host_points[~matched[host_points]]
            damage = int(np.count_nonzero(pred[host_other])) / max(len(host_other), 1)
            members_file = None
            if args.members_dir:
                members_file = f"row_{len(rows):04d}.npz"
                np.savez_compressed(args.members_dir / members_file, members=comp.astype(np.int64))
            rows.append({
                "candidate_id": len(rows),
                "host": int(host),
                "frame": cand["frame"],
                "mask_id": int(cand["mask_id"]),
                "positive_seeds": cand["support"],
                "seed_auc": round(float(auc), 4),
                "cut_points": int(len(comp)),
                "centroid": [round(float(v), 4) for v in xyz[comp].mean(axis=0)],
                "bbox_min": [round(float(v), 4) for v in xyz[comp].min(axis=0)],
                "bbox_max": [round(float(v), 4) for v in xyz[comp].max(axis=0)],
                "extent_m": round(float(np.linalg.norm(xyz[comp].max(axis=0) - xyz[comp].min(axis=0))), 4),
                "best_target": best_target["instance"] if best_target else None,
                "best_class": best_target["class"] if best_target else None,
                "iou": round(best_iou, 4),
                "damage": round(float(damage), 4),
                "accepted": bool(best_iou >= 0.25 and damage <= 0.05),
                "members_file": members_file,
            })
    # best candidate per target
    per_target = {}
    for row in rows:
        if row["best_target"] is None:
            continue
        key = int(row["best_target"])
        if key not in per_target or row["iou"] > per_target[key]["iou"]:
            per_target[key] = row
    hits = [key for key, row in per_target.items() if row["iou"] >= 0.25 and row["damage"] <= 0.05]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "scene": args.scene,
        "targets": len(targets),
        "candidates": len(rows),
        "per_target_best": per_target,
        "hits": hits,
        "hits_count": len(hits),
        "rows": rows,
        "note": "candidate-level; GT only target list/eval; seeds/cuts no GT",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"targets": len(targets), "candidates": len(rows),
                      "hits": len(hits), "target_hits": hits}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
