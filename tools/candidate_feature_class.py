#!/usr/bin/env python3
"""Class-prototype scores for existing candidate ledgers (no GT).

Class prototypes are means of A0-predicted instance features for each predicted
class.  A candidate is scored by the mean SAGA feature in a 3D neighborhood
around its centroid.  A0 labels are predictions, not GT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.host_candidate_cut import load_features, load_xyz


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--radius", type=float, default=0.0,
                        help="0 = max(0.10, 0.5 * candidate extent)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.scene_root.resolve()
    xyz = load_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    features = load_features(root / args.features)
    prediction = json.loads((args.predictions / "output.json").read_text())
    labels = np.asarray(prediction["point_labels"], dtype=np.int64)
    instances = prediction["instances"]

    # A0-only class prototypes
    prototypes = {}
    for label in np.unique(labels):
        if label < 0:
            continue
        info = instances.get(str(int(label)))
        if not info:
            continue
        cls = str(info.get("class", "")).lower()
        if not cls:
            continue
        mask = labels == label
        if np.count_nonzero(mask) < 10:
            continue
        mean = features[mask].mean(axis=0)
        prototypes.setdefault(cls, []).append(mean / max(np.linalg.norm(mean), 1e-8))
    proto = {cls: np.mean(np.stack(vecs), axis=0) for cls, vecs in prototypes.items()}
    proto = {cls: vec / max(np.linalg.norm(vec), 1e-8) for cls, vec in proto.items()}
    names = sorted(proto)
    matrix = np.stack([proto[name] for name in names]) if names else np.zeros((0, features.shape[1]))

    rows = json.loads(args.ledger.read_text(encoding="utf-8"))["rows"]
    out = []
    for row in rows:
        host = int(row["host"])
        host_mask = labels == host
        host_xyz = xyz[host_mask]
        host_features = features[host_mask]
        center = np.asarray(row["centroid"], dtype=float)
        extent = float(row.get("extent_m", 0.0) or 0.0)
        radius = args.radius if args.radius > 0 else max(0.10, 0.5 * extent)
        distance = np.linalg.norm(host_xyz - center, axis=1)
        local = np.flatnonzero(distance <= radius)
        if len(local) < 3:
            order = np.argsort(distance)[:50]
            local = order
        vec = host_features[local].mean(axis=0)
        vec = vec / max(np.linalg.norm(vec), 1e-8)
        sim = matrix @ vec if len(matrix) else np.zeros(0)
        order = np.argsort(-sim)
        out.append({
            **row,
            "feature_radius": round(float(radius), 4),
            "feature_points": int(len(local)),
            "feature_top1": names[int(order[0])] if len(order) else None,
            "feature_cosine": round(float(sim[order[0]]), 4) if len(order) else None,
            "feature_top3": [[names[int(i)], round(float(sim[i]), 4)] for i in order[:3]],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "classes": names,
        "prototype_sources": {name: len(prototypes[name]) for name in names},
        "rows": out,
        "note": "A0 predicted label prototypes; no GT",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(out), "classes": len(names)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
