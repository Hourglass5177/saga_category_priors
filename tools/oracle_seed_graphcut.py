"""P0.5 GT-seeded graph cut for host decomposition (oracle diagnostic).

Same 8e6 absorbed targets as P0.  Target seeds are hard sink constraints; a
fixed set of far host points are hard source constraints.  Unary terms use
target/host feature prototypes; pairwise terms use spatial kNN + feature
cosine.  No threshold sweep, no evaluation-set tuning.

This is still oracle: GT defines seeds and the host background.  It is a
diagnostic, not an automatic method.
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

TARGET = {"cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="8e6ff28354")
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.2, 0.4])
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--knn", type=int, default=8)
    parser.add_argument("--radius", type=float, default=0.15)
    parser.add_argument("--unary-scale", type=float, default=1000.0)
    parser.add_argument("--pair-scale", type=float, default=1000.0)
    parser.add_argument("--host-seed-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only-absorbed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import maximum_flow
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features

    rng = np.random.default_rng(args.seed)
    xyz = load_ply_xyz(args.scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    features = read_ply_features(args.scene_root / args.features, FEATURE_PREFIX)
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    summary = json.loads((args.gt / f"{args.scene}.json").read_text(encoding="utf-8"))
    classes = summary.get("instance_classes") or []
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    labels = np.asarray(json.loads((args.predictions / "output.json").read_text(encoding="utf-8"))
                        ["point_labels"], dtype=np.int64)
    rows = []
    for instance in np.unique(truth):
        if instance <= 0 or instance - 1 >= len(classes):
            continue
        name = str(classes[instance - 1]).lower()
        if name not in TARGET:
            continue
        own_mask = truth == instance
        own = np.flatnonzero(own_mask)
        if len(own) < 20:
            continue
        values, counts = np.unique(labels[own], return_counts=True)
        host = int(values[np.argmax(counts)])
        host_points = np.flatnonzero(labels == host)
        if host < 0 or len(host_points) < 20:
            continue
        own_host = np.intersect1d(own, host_points)
        host_non_target = np.setdiff1d(host_points, own)
        if len(own_host) < 20 or len(host_non_target) < 20:
            continue
        baseline_iou = 0.0
        baseline_cover = 0.0
        for prediction in np.unique(labels[labels >= 0]):
            predicted = labels == prediction
            inter = int(np.count_nonzero(predicted & own_mask))
            if inter == 0:
                continue
            baseline_iou = max(baseline_iou, inter / float(np.count_nonzero(predicted | own_mask)))
            baseline_cover = max(baseline_cover, inter / max(len(own), 1))
        if args.only_absorbed and not (baseline_iou < 0.25 and baseline_cover >= 0.5):
            continue
        host_xyz = xyz[host_points]
        host_features = features[host_points]
        tree = cKDTree(host_xyz)
        for fraction in args.fractions:
            seed_count = max(1, int(round(fraction * len(own_host))))
            seed_count = min(seed_count, len(own_host) - 1)
            if seed_count < 1:
                continue
            for draw in range(args.draws):
                seeds = rng.choice(own_host, size=seed_count, replace=False)
                eval_own = np.setdiff1d(own_host, seeds)
                if len(eval_own) < 10:
                    continue
                target_proto = features[seeds].mean(axis=0)
                host_proto = features[host_non_target].mean(axis=0)
                target_proto = target_proto / max(np.linalg.norm(target_proto), 1e-8)
                host_proto = host_proto / max(np.linalg.norm(host_proto), 1e-8)
                affinity = host_features @ target_proto - host_features @ host_proto
                # source = host, sink = target.  Data terms: s->i for target,
                # i->t for host; hard target seeds forced to sink.
                target_cost = np.maximum(0.0, -affinity) * args.unary_scale
                host_cost = np.maximum(0.0, affinity) * args.unary_scale
                n = len(host_points)
                source, sink = n, n + 1
                rr, cc, cap = [], [], []
                for i in range(n):
                    if host_cost[i] > 0:
                        rr.append(source); cc.append(i); cap.append(int(host_cost[i]) + 1)
                    if target_cost[i] > 0:
                        rr.append(i); cc.append(sink); cap.append(int(target_cost[i]) + 1)
                # hard target seeds: i -> sink (cut if host/source)
                seed_pos = np.searchsorted(host_points, seeds)
                for position in seed_pos:
                    rr.append(int(position)); cc.append(sink); cap.append(10**9)
                # hard host seeds: source -> i (cut if target/sink)
                host_seed_count = max(1, int(args.host_seed_ratio * len(host_non_target)))
                centroid = xyz[seeds].mean(axis=0)
                host_non_target_pos = np.searchsorted(host_points, host_non_target)
                d = np.linalg.norm(host_xyz[host_non_target_pos] - centroid, axis=1)
                far_pos = host_non_target_pos[np.argsort(d)[-host_seed_count:]]
                for position in far_pos:
                    rr.append(source); cc.append(int(position)); cap.append(10**9)
                # kNN pairwise; undirected cut represented by both arcs
                dist, near = tree.query(host_xyz, k=min(args.knn + 1, n), workers=-1)
                for column in range(1, near.shape[1]):
                    valid = np.isfinite(dist[:, column]) & (dist[:, column] <= args.radius)
                    ii = np.flatnonzero(valid)
                    jj = near[ii, column]
                    cosine = np.einsum("ij,ij->i", host_features[ii], host_features[jj])
                    weight = args.pair_scale * np.exp((cosine - 1.0) / 0.10) * np.exp(-dist[ii, column] / 0.10)
                    weight = np.maximum(weight.astype(np.int64), 1)
                    rr.extend(ii.tolist()); cc.extend(jj.tolist()); cap.extend(weight.tolist())
                    rr.extend(jj.tolist()); cc.extend(ii.tolist()); cap.extend(weight.tolist())
                graph = coo_matrix((np.asarray(cap, dtype=np.int64), (rr, cc)),
                                   shape=(n + 2, n + 2)).tocsr()
                result = maximum_flow(graph, source, sink)
                residual = graph - result.flow
                # reachable from source in residual graph
                seen = np.zeros(n + 2, dtype=bool)
                stack = [source]
                seen[source] = True
                indptr, indices, data = residual.indptr, residual.indices, residual.data
                while stack:
                    node = stack.pop()
                    for offset in range(indptr[node], indptr[node + 1]):
                        nxt = int(indices[offset])
                        if data[offset] > 0 and not seen[nxt]:
                            seen[nxt] = True
                            stack.append(nxt)
                target_pred = ~seen[:n]  # sink side
                selected = host_points[target_pred]
                predicted = np.zeros(len(xyz), dtype=bool)
                predicted[selected] = True
                eval_mask = np.zeros(len(xyz), dtype=bool)
                eval_mask[eval_own] = True
                inter = int(np.count_nonzero(predicted & eval_mask))
                union = int(np.count_nonzero(predicted | eval_mask))
                iou = inter / max(union, 1)
                damage = int(np.count_nonzero(predicted[host_non_target])) / max(len(host_non_target), 1)
                rows.append({"instance": int(instance), "class": name, "own": int(len(own)),
                             "own_in_host": int(len(own_host)), "host": host,
                             "host_support": int(len(host_points)), "fraction": float(fraction),
                             "draw": int(draw), "seed_count": int(seed_count),
                             "eval_count": int(len(eval_own)), "iou": round(float(iou), 4),
                             "damage": round(float(damage), 4),
                             "baseline_iou": round(float(baseline_iou), 4),
                             "baseline_cover": round(float(baseline_cover), 4)})
    # Aggregate by fraction: median IoU/damage per target, pass count.
    summary_rows = []
    for fraction in sorted({row["fraction"] for row in rows}):
        by_target = {}
        for row in rows:
            if row["fraction"] == fraction:
                by_target.setdefault(row["instance"], []).append(row)
        stats = []
        for instance, values in by_target.items():
            iou = float(np.median([v["iou"] for v in values]))
            damage = float(np.median([v["damage"] for v in values]))
            stats.append({"instance": instance, "class": values[0]["class"],
                          "iou_median": round(iou, 4), "damage_median": round(damage, 4),
                          "pass": bool(iou >= 0.25 and damage <= 0.05)})
        summary_rows.append({"fraction": fraction, "targets": len(stats),
                             "targets_iou_ge_025": sum(1 for s in stats if s["iou_median"] >= 0.25),
                             "targets_pass": sum(1 for s in stats if s["pass"]),
                             "median_iou": round(float(np.median([s["iou_median"] for s in stats])), 4)
                             if stats else None, "target_stats": stats})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scene": args.scene, "rows": rows, "summary": summary_rows,
                                       "note": "GT seeds/host constraints; oracle graph-cut diagnostic"},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    for row in summary_rows:
        print(f"fraction={row['fraction']:.2f} targets={row['targets']} "
              f"iou>=.25={row['targets_iou_ge_025']} pass={row['targets_pass']} "
              f"median_iou={row['median_iou']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
