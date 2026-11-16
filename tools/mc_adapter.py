"""Build 3-D instance clusters from per-frame masks with view-consensus clustering.

This is a clean-room implementation of the view-consensus mask graph described by
Yan et al., "MaskClustering" (CVPR 2024, arXiv:2401.07745).  We do not vendor the
official repository (it currently has no LICENSE file); the graph logic below is
implemented from the paper and uses this project's existing projection, z-buffer
and mask readers.

Nodes are per-frame masks.  Two nodes are connected when, over all frames that see
both, a third frame's mask contains both often enough (view consensus rate).  Nodes
are merged iteratively while lowering the minimum observer count.  The result is a
set of class-agnostic 3-D mask clusters, before any category prior is applied.

    python tools/mc_adapter.py --scene scene0100_00 \
        --masks $W/amg_masks/scene0100_00 --saga-root $S \
        --output $W/outputs/mc-20261117/clusters/scene0100_00.json

No ground truth is read here.  GT is only used later by evaluation scripts.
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


def _components(matrix: np.ndarray) -> np.ndarray:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    graph = csr_matrix(matrix.astype(np.int8))
    _, labels = connected_components(graph, directed=False)
    return labels


def _observer_thresholds(visible: np.ndarray) -> list[float]:
    """Quantiles used by MaskClustering: 95%, 90%, ..., 0% of observer counts."""
    counts = visible.astype(np.float32) @ visible.astype(np.float32).T
    values = counts[counts > 0]
    if not len(values):
        return [1.0]
    thresholds = []
    for percentile in range(95, -5, -5):
        value = float(np.percentile(values, percentile))
        if value <= 1.0:
            if percentile < 50:
                break
            value = 1.0
        thresholds.append(value)
    return thresholds


def _mask_sets(args) -> tuple[np.ndarray, list[dict], int]:
    """Project every frame's masks onto Gaussians.

    Returns (point_in_mask, records, frame_count).  `point_in_mask[i, f]` is the
    1-based mask id that Gaussian i falls into in frame f (0 = background or a
    boundary point shared by several masks).
    """
    import torch
    from scipy.spatial import cKDTree  # noqa: F401  (kept for downstream parity)

    from category_priors.evaluator import load_ply_xyz
    from tools.mask_vote_score import (block_max, project, qvec_to_rotation,
                                       read_cameras, read_images)

    root = args.saga_root / args.scene
    sparse = root / "fastRecon/dense/sparse/0"
    cameras = read_cameras(sparse / "cameras.txt")
    images = read_images(sparse / "images.txt")
    by_name = {image["name"].split(".")[0]: image for image in images.values()}
    xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/"
                              "scene_point_cloud.ply")
    mask_paths = sorted(args.masks.glob("frame-*.pt"))
    if args.max_frames:
        stride = max(1, len(mask_paths) // args.max_frames)
        mask_paths = mask_paths[::stride][: args.max_frames]
    paired = [(path, by_name[path.stem]) for path in mask_paths if path.stem in by_name]
    if not paired:
        raise SystemExit(f"no mask/camera pairs under {args.masks}")

    point_count = len(xyz)
    frame_count = len(paired)
    point_in_mask = np.zeros((point_count, frame_count), dtype=np.uint16)
    boundary = np.zeros(point_count, dtype=bool)
    records: list[dict] = []
    factor = args.factor

    for frame_index, (path, image) in enumerate(paired):
        camera = cameras[image["camera"]]
        rotation = qvec_to_rotation(image["q"])
        u, v, depth = project(xyz, rotation, image["t"], camera)
        height, width = camera["h"] // factor, camera["w"] // factor
        cu = np.floor(u / factor).astype(np.int64)
        cv = np.floor(v / factor).astype(np.int64)
        inside = ((depth > 0.1) & (cu >= 0) & (cu < width)
                  & (cv >= 0) & (cv < height))
        zbuffer = np.full((height, width), np.inf)
        np.minimum.at(zbuffer, (cv[inside], cu[inside]), depth[inside])
        visible = inside & (depth <= zbuffer[cv.clip(0, height - 1),
                                              cu.clip(0, width - 1)] + args.depth_tolerance)
        visible_index = np.flatnonzero(visible)
        if not len(visible_index):
            continue
        cells = np.stack([cv[visible_index], cu[visible_index]], axis=1)
        masks = np.asarray(torch.load(path, map_location="cpu"), dtype=bool)
        for mask_id, mask in enumerate(masks):
            if float(mask.mean()) > args.max_mask_area:
                continue
            coarse = block_max(mask, factor)
            if coarse.shape[0] != height or coarse.shape[1] != width:
                continue
            hit = coarse[cells[:, 0], cells[:, 1]]
            members = visible_index[hit]
            if len(members) < args.min_support:
                continue
            # Points covered by more than one mask in this frame are boundaries;
            # MaskClustering excludes them from containment counting.
            assigned = point_in_mask[members, frame_index]
            conflict = assigned != 0
            if conflict.any():
                boundary[members[conflict]] = True
            point_in_mask[members, frame_index] = mask_id + 1
            records.append({"frame_index": frame_index, "frame": path.stem,
                            "mask_id": mask_id, "members": members})
    return point_in_mask, records, frame_count


def _mask_nodes(args, point_in_mask: np.ndarray, records: list[dict],
                frame_count: int) -> tuple[list[dict], dict[tuple[int, int], int]]:
    """Compute each mask's visible frames and contained masks (paper Sec. 3)."""
    by_frame_mask = {(record["frame_index"], record["mask_id"]): index
                     for index, record in enumerate(records)}
    mask_count = len(records)
    visible = np.zeros((mask_count, frame_count), dtype=bool)
    contained = np.zeros((mask_count, mask_count), dtype=bool)
    kept: list[dict] = []

    # Recompute the shared-boundary points exactly: a point is a boundary if it
    # was seen by more than one mask in any frame.  We stored only the last id;
    # rebuild from records to stay faithful to the paper.
    seen_per_frame: dict[int, set[int]] = {}
    boundary_points: set[int] = set()
    for record in records:
        frame = record["frame_index"]
        current = seen_per_frame.setdefault(frame, set())
        members = set(int(value) for value in record["members"])
        boundary_points.update(current.intersection(members))
        current.update(members)
    boundary_mask = np.zeros(point_in_mask.shape[0], dtype=bool)
    if boundary_points:
        boundary_mask[np.fromiter(boundary_points, dtype=np.int64)] = True

    for index, record in enumerate(records):
        frame_index = record["frame_index"]
        members = np.asarray(record["members"], dtype=np.int64)
        valid = members[~boundary_mask[members]]
        if not len(valid):
            continue
        matrix = point_in_mask[valid, :]
        possibly = np.flatnonzero((matrix > 0).sum(axis=0) > 0)
        visible_frames = 0
        split_frames = 0
        for frame in possibly:
            counts = np.bincount(matrix[:, frame], minlength=2)
            nonzero = int((counts > 0).sum())
            if nonzero == 0:
                continue
            invisible_ratio = counts[0] / max(int(counts.sum()), 1)
            non_background = int(counts.sum() - counts[0])
            if (1.0 - invisible_ratio < args.mask_visible_threshold
                    and non_background < args.min_contained_points):
                continue
            visible_frames += 1
            local = counts.copy()
            local[0] = 0
            winner = int(np.argmax(local))
            ratio = local[winner] / max(int(local.sum()), 1)
            if ratio > args.contained_threshold and (frame, winner - 1) in by_frame_mask:
                visible[index, frame] = True
                contained[index, by_frame_mask[(frame, winner - 1)]] = True
            else:
                split_frames += 1
        if visible_frames == 0 or split_frames / visible_frames > args.undersegment_threshold:
            continue
        kept.append({"global_index": index, "frame_index": frame_index,
                     "frame": record["frame"], "mask_id": record["mask_id"],
                     "masks": [(record["frame"], record["mask_id"])],
                     "frames": [record["frame"]],
                     "members": members, "visible": visible[index].copy(),
                     "contained": contained[index].copy()})
    if not kept:
        raise SystemExit("no valid mask nodes after filtering")
    # Columns of `contained` refer to *all* mask records; masks that are not
    # nodes must not act as observers (same role as MaskClustering's
    # undersegment masks).
    keep = np.zeros(mask_count, dtype=bool)
    keep[[node["global_index"] for node in kept]] = True
    for node in kept:
        node["contained"] = node["contained"] & keep
    return kept, by_frame_mask


def _cluster(nodes: list[dict], args) -> list[dict]:
    visible = np.stack([node["visible"] for node in nodes], axis=0).astype(np.float32)
    contained = np.stack([node["contained"] for node in nodes], axis=0).astype(np.float32)
    thresholds = _observer_thresholds(visible)
    current = nodes
    for threshold in thresholds:
        vis = np.stack([node["visible"] for node in current], axis=0).astype(np.float32)
        con = np.stack([node["contained"] for node in current], axis=0).astype(np.float32)
        observer = vis @ vis.T
        supporter = con @ con.T
        rate = supporter / (observer + 1e-7)
        adjacency = (rate >= args.connect_threshold) & (observer >= threshold)
        np.fill_diagonal(adjacency, False)
        labels = _components(adjacency)
        merged = []
        for label in sorted(set(int(value) for value in labels)):
            group = [current[index] for index in np.flatnonzero(labels == label)]
            if not group:
                continue
            merged.append({
                "visible": np.logical_or.reduce([item["visible"] for item in group]),
                "contained": np.logical_or.reduce([item["contained"] for item in group]),
                "members": np.unique(np.concatenate([item["members"] for item in group])),
                "masks": [pair for item in group for pair in item["masks"]],
                "frames": sorted({frame for item in group for frame in item["frames"]}),
            })
        current = merged
        if args.debug:
            print(f"observer>={threshold:.2f} nodes={len(current)}", flush=True)
        if len(current) <= 1:
            break
    return current


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--max-mask-area", type=float, default=0.25)
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--depth-tolerance", type=float, default=0.15)
    parser.add_argument("--mask-visible-threshold", type=float, default=0.3)
    parser.add_argument("--contained-threshold", type=float, default=0.5)
    parser.add_argument("--undersegment-threshold", type=float, default=0.5)
    parser.add_argument("--min-contained-points", type=int, default=500)
    parser.add_argument("--connect-threshold", type=float, default=0.5)
    parser.add_argument("--min-cluster-support", type=int, default=40)
    parser.add_argument("--max-cluster-extent", type=float, default=4.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.evaluator import load_ply_xyz
    root = args.saga_root / args.scene
    xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/"
                              "scene_point_cloud.ply")
    point_in_mask, records, frame_count = _mask_sets(args)
    nodes, _ = _mask_nodes(args, point_in_mask, records, frame_count)
    clusters = _cluster(nodes, args)
    payload = {"scene": args.scene, "frames": frame_count, "mask_records": len(records),
               "nodes": len(nodes), "clusters": []}
    for index, cluster in enumerate(clusters):
        members = np.asarray(cluster["members"], dtype=np.int64)
        if len(members) < args.min_cluster_support:
            continue
        points = xyz[members]
        extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        if extent > args.max_cluster_extent:
            continue
        payload["clusters"].append({
            "id": len(payload["clusters"]), "support": int(len(members)),
            "extent": round(extent, 4), "frames": cluster["frames"],
            "masks": [[frame, int(mask_id)] for frame, mask_id in cluster["masks"]],
            "members": [int(value) for value in members],
        })
    payload["clusters"].sort(key=lambda item: -item["support"])
    for index, cluster in enumerate(payload["clusters"]):
        cluster["id"] = index
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"scene": args.scene, "frames": frame_count, "records": len(records),
                      "nodes": len(nodes), "clusters": len(payload["clusters"]),
                      "median_support": float(np.median([c["support"] for c in payload["clusters"]]))
                      if payload["clusters"] else 0.0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
