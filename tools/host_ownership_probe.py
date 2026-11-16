"""Diagnose whether a host-absorbed target is an assignment or a clustering case.

For one GT instance:
  * map GT vertices to Gaussians (same 5 cm nearest-vertex rule as target_eval);
  * find the prediction instance that owns the majority of its Gaussians (the host);
  * load the tile centres saved by scale_adaptive_cluster --centers-out;
  * ask whether a small, non-host centre exists within --candidate-radius of the
    target centroid, and what fraction of the target Gaussians are spatially
    closest to such a centre.

This is a diagnosis, not a new mechanism.  A small centre that exists but loses
most Gaussians means the next test should change ownership/assignment; no small
centre means the next test must split the host / use 2D masks.

    python tools/host_ownership_probe.py --scene scene0389_00 --gt-instance 29 \
        --centers ../outputs/fix-20261115-p2a/centers/scene0389_00.npz \
        --predictions ../outputs/fix-20261115-full/all70_clip \
        --output ../outputs/fix-20261115-p2a/probe_scene0389_00_29.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
DEFAULT_GT = Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gt-instance", type=int, required=True)
    parser.add_argument("--centers", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--candidate-radius", type=float, default=0.6)
    parser.add_argument("--candidate-min-support", type=int, default=40)
    parser.add_argument("--candidate-max-support", type=int, default=3000)
    parser.add_argument("--repro", type=Path, default=None,
                        help="optional output.json from the centres rerun; reports label match")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from tools.target_eval import _vertex_instance_classes

    xyz = load_ply_xyz(args.saga_root / args.scene / "output_models/point_cloud/"
                       "iteration_30000/scene_point_cloud.ply")
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius,
                                              workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    own = truth == args.gt_instance
    if not own.any():
        raise SystemExit(f"GT instance {args.gt_instance} has no mapped Gaussians")
    payload = json.loads((args.predictions / args.scene / "output.json").read_text(
        encoding="utf-8"))
    labels = np.asarray(payload["point_labels"], dtype=np.int64).reshape(-1)
    if labels.shape != (len(xyz),):
        raise SystemExit(f"prediction has {labels.shape[0]} labels for {len(xyz)} Gaussians")

    values, counts = np.unique(labels[own], return_counts=True)
    order = np.argsort(-counts)
    host = int(values[order[0]])
    host_share = float(counts[order[0]] / max(int(own.sum()), 1))
    host_mask = labels == host if host >= 0 else np.zeros(len(labels), dtype=bool)
    host_support = int(host_mask.sum())
    gt_class = _vertex_instance_classes(ground.semantic, ground.instance,
                                        load_taxonomy().canonical_classes).get(
                                            args.gt_instance)

    data = np.load(args.centers)
    centres = np.asarray(data["xyz_centers"], dtype=np.float64)
    support = np.asarray(data["support"], dtype=np.int64)
    radii = np.asarray(data["radii"], dtype=np.float64)
    span = np.asarray(data["span"], dtype=np.float64)
    origin = np.asarray(data["origin"], dtype=np.float64)
    world = origin + centres * np.where(span > 1e-6, span, 1.0)
    target_centroid = xyz[own].mean(axis=0)
    host_centroid = (xyz[host_mask].mean(axis=0) if host_mask.any()
                     else np.full(3, np.nan))
    d_target = np.linalg.norm(world - target_centroid, axis=1)
    d_host = np.linalg.norm(world - host_centroid, axis=1) if np.isfinite(host_centroid).all() \
        else np.full(len(world), np.inf)
    host_center = int(np.argmin(d_host)) if len(world) else -1
    candidate_max = max(args.candidate_max_support, 3 * int(own.sum()))
    candidates = []
    for index in np.argsort(d_target):
        if d_target[index] > args.candidate_radius:
            break
        if index == host_center:
            continue
        if support[index] < args.candidate_min_support:
            continue
        if support[index] > candidate_max:
            continue
        candidates.append(index)
    candidate_set = set(candidates)
    if len(world):
        _, nearest_center = cKDTree(world).query(xyz[own], k=1)
        nearest_candidate_fraction = float(np.mean(
            [int(index) in candidate_set for index in nearest_center]))
    else:
        nearest_candidate_fraction = 0.0

    if not candidates:
        classification = "clustering_merge"
    elif nearest_candidate_fraction >= 0.10:
        classification = "assignment_competition"
    else:
        classification = "host_center_dominant"

    repro_match = None
    if args.repro is not None:
        repro_payload = json.loads((args.repro / "output.json").read_text(encoding="utf-8"))
        repro_labels = np.asarray(repro_payload["point_labels"], dtype=np.int64).reshape(-1)
        repro_match = bool(repro_labels.shape == labels.shape
                           and np.array_equal(repro_labels, labels))

    result = {
        "scene": args.scene,
        "gt_instance": args.gt_instance,
        "gt_class": gt_class,
        "target_support": int(own.sum()),
        "host_instance": host,
        "host_support": host_support,
        "host_share": round(host_share, 4),
        "noise_share": round(float(np.mean(labels[own] < 0)), 4),
        "target_centroid": [round(float(v), 4) for v in target_centroid],
        "host_centroid": [round(float(v), 4) for v in host_centroid],
        "centres": int(len(world)),
        "host_centre_index": host_center,
        "host_centre_distance": round(float(d_host[host_center]), 4)
        if host_center >= 0 else None,
        "candidate_centres": [
            {"index": int(index),
             "distance": round(float(d_target[index]), 4),
             "support": int(support[index]),
             "radius": round(float(radii[index]), 4)}
            for index in candidates[:12]],
        "nearest_candidate_fraction": round(nearest_candidate_fraction, 4),
        "classification": classification,
        "repro_labels_match": repro_match,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
