"""Run the official MaskClustering graph core on a 3DGS scene.

Graph logic is vendored from Yan et al., "MaskClustering" (CVPR 2024,
arXiv:2401.07745, https://github.com/PKU-EPIC/MaskClustering) in
`tools/mc_official/`; only the data adapter is ours (`tools/mc_backprojection.py`).
The upstream repository has no LICENSE file; use is with the project owner's
explicit permission, and the paper must be cited in any publication.

    python tools/mc_adapter.py --scene scene0100_00 \
        --masks $W/amg_masks/scene0100_00 --saga-root $S \
        --output $W/outputs/mc-20261117/clusters/scene0100_00.json

No ground truth is read here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--max-mask-area", type=float, default=0.25)
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--priority", choices=("small", "large", "score"), default="small")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--depth-tolerance", type=float, default=0.15)
    parser.add_argument("--overlap-limit", type=float, default=0.0,
                        help="0 = classic overwrite; 0.2 = keep masks with <=20%% overlap")
    parser.add_argument("--mask-visible-threshold", type=float, default=0.3)
    parser.add_argument("--contained-threshold", type=float, default=0.5)
    parser.add_argument("--undersegment-filter-threshold", type=float, default=0.5)
    parser.add_argument("--view-consensus-threshold", type=float, default=0.5)
    parser.add_argument("--min-cluster-support", type=int, default=40)
    parser.add_argument("--max-cluster-extent", type=float, default=4.0)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tools.mc_backprojection import MaskSequence
    from tools.mc_official.construction import mask_graph_construction
    from tools.mc_official.iterative_clustering import iterative_clustering

    dataset = MaskSequence(args.scene, args.saga_root, args.masks, args.factor,
                           args.min_support, args.max_mask_area, args.priority,
                           args.max_frames, args.depth_tolerance, args.overlap_limit)
    graph_args = SimpleNamespace(
        debug=args.debug,
        mask_visible_threshold=args.mask_visible_threshold,
        contained_threshold=args.contained_threshold,
        undersegment_filter_threshold=args.undersegment_filter_threshold,
    )
    nodes, thresholds, mask_point_clouds, _ = mask_graph_construction(
        graph_args, dataset.get_scene_points(), dataset.frame_list, dataset)
    objects = iterative_clustering(nodes, thresholds, args.view_consensus_threshold,
                                   args.debug)
    xyz = dataset.get_scene_points()
    payload = {"scene": args.scene, "frames": len(dataset.frame_list),
               "mask_records": len(mask_point_clouds), "nodes": len(nodes),
               "clusters": []}
    for node in objects:
        members = np.asarray(sorted(node.point_ids), dtype=np.int64)
        if len(members) < args.min_cluster_support:
            continue
        points = xyz[members]
        extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        if extent > args.max_cluster_extent:
            continue
        payload["clusters"].append({
            "id": len(payload["clusters"]), "support": int(len(members)),
            "extent": round(extent, 4),
            "frames": sorted({str(frame) for frame, _ in node.mask_list}),
            "masks": [[str(frame), int(mask_id)] for frame, mask_id in node.mask_list],
            "members": [int(value) for value in members],
        })
    payload["clusters"].sort(key=lambda item: -item["support"])
    for index, cluster in enumerate(payload["clusters"]):
        cluster["id"] = index
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"scene": args.scene, "frames": len(dataset.frame_list),
                      "records": len(mask_point_clouds), "nodes": len(nodes),
                      "clusters": len(payload["clusters"]),
                      "median_support": float(np.median([c["support"] for c in payload["clusters"]]))
                      if payload["clusters"] else 0.0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
