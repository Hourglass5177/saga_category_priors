"""Feature-guided split of large A0 clusters (dev prototype).

A0 merges small targets into large host clusters.  This tool keeps the A0
backbone and splits a cluster only when its spatial kNN graph, cut at a feature
cosine threshold, yields compact, coherent components in the target support
range.  GT is never read here; scannetpp_eval scores the result afterwards.

    python tools/feature_guided_split.py --scene-root <8e6> \
      --predictions <a0>/8e6ff28354 --output <out>/8e6ff28354 \
      --cosine 0.70 --radius 0.05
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--cosine", type=float, default=0.70)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--knn", type=int, default=8)
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--max-support", type=int, default=4000)
    parser.add_argument("--max-extent", type=float, default=1.5)
    parser.add_argument("--min-coherence", type=float, default=0.5)
    parser.add_argument("--max-components", type=int, default=400)
    args = parser.parse_args()

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_columns, read_ply_features

    xyz = read_ply_columns(args.scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply",
                           ["x", "y", "z"])
    features = read_ply_features(args.scene_root / args.features, FEATURE_PREFIX)
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    payload = json.loads((args.predictions / "output.json").read_text(encoding="utf-8"))
    labels = np.asarray(payload["point_labels"], dtype=np.int64).copy()
    next_label = int(labels.max()) + 1
    accepted = []
    for label in sorted(int(v) for v in np.unique(labels) if v >= 0):
        index = np.flatnonzero(labels == label)
        if len(index) <= args.max_support:
            continue
        points = xyz[index]
        tree = cKDTree(points)
        distance, nearest = tree.query(points, k=min(args.knn + 1, len(points)), workers=-1)
        rows, cols, weights = [], [], []
        for column in range(1, nearest.shape[1]):
            other = nearest[:, column]
            valid = np.isfinite(distance[:, column]) & (distance[:, column] <= args.radius)
            source = np.flatnonzero(valid)
            target = other[valid]
            if len(source) == 0:
                continue
            cosine = np.einsum("ij,ij->i", features[index[source]], features[index[target]])
            keep = cosine >= args.cosine
            rows.extend(source[keep].tolist())
            cols.extend(target[keep].tolist())
        if not rows:
            continue
        graph = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                           shape=(len(index), len(index))).tocsr()
        _, component = connected_components(graph, directed=False)
        for component_id in np.unique(component):
            members = np.flatnonzero(component == component_id)
            if not (args.min_support <= len(members) <= args.max_support):
                continue
            component_xyz = points[members]
            extent = float(np.linalg.norm(component_xyz.max(axis=0) - component_xyz.min(axis=0)))
            if extent > args.max_extent:
                continue
            mean = features[index[members]].mean(axis=0)
            mean = mean / max(np.linalg.norm(mean), 1e-8)
            coherence = float((features[index[members]] @ mean).mean())
            if coherence < args.min_coherence:
                continue
            if len(accepted) >= args.max_components:
                break
            labels[index[members]] = next_label
            accepted.append({"parent": label, "label": next_label, "support": int(len(members)),
                             "extent": round(extent, 4), "coherence": round(coherence, 4)})
            next_label += 1
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "output.json").write_text(
        json.dumps({"scene": args.scene_root.name, "point_labels": labels.tolist()}), encoding="utf-8")
    report = {"scene": args.scene_root.name, "parent_clusters": int(len(np.unique(labels[labels >= 0]))),
              "accepted_components": accepted, "accepted": len(accepted),
              "params": {key: getattr(args, key) for key in
                         ("cosine", "radius", "knn", "min_support", "max_support", "max_extent",
                          "min_coherence", "max_components")}}
    (args.output / "split_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
    print(json.dumps({"accepted": len(accepted), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
