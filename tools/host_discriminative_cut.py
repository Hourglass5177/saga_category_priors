#!/usr/bin/env python3
"""Per-host 2D-seeded discriminative cut for absorbed objects.

The method is deliberately small:
  * host members come from an existing A0 prediction;
  * positive/negative seeds come from 2D SAM masks (no GT seeds);
  * a per-host logistic classifier / prototype learns the instance direction;
  * a max-flow graph cut extracts the object, with host protection.

GT is only used to choose the fixed oracle-target pilot and to score it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

TARGET_CLASSES = {"cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can"}


def load_xyz(path: Path) -> np.ndarray:
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"]
    return np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], 1).astype(np.float64)


def load_features(path: Path) -> np.ndarray:
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"]
    names = [n for n in v.data.dtype.names if n.startswith("f_")]
    if not names:
        raise SystemExit(f"no f_* feature columns in {path}")
    matrix = np.stack([np.asarray(v[n]) for n in names], 1).astype(np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-8)


def load_mask_map(path: Path) -> np.ndarray | None:
    if path.suffix == ".npz":
        payload = np.load(path)
        for key in ("default", "masks", "mask"):
            if key in payload:
                return np.asarray(payload[key])
        return None
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    value = np.asarray(value)
    if value.ndim == 3:
        # fallback: first mask / stack ids
        return value.astype(np.int64).argmax(axis=0)
    return value.astype(np.int64)


def camera_mask_map(cameras, mask_dir: Path, frames: int) -> list[tuple]:
    by_stem = {}
    for cam in cameras:
        by_stem[builder(cam.image_name)] = cam
    selected = []
    for path in sorted(mask_dir.glob("*.npz")) + sorted(mask_dir.glob("*.pt")):
        cam = by_stem.get(builder(path.stem))
        if cam is None:
            continue
        selected.append((cam, path))
        if frames and len(selected) >= frames:
            break
    return selected


def builder(name: str) -> str:
    name = Path(name).stem
    return name.replace("-", "_").replace(".", "_").lower()


def project(camera, xyz: np.ndarray):
    matrix = camera.full_proj_transform.detach().cpu().numpy()
    points = np.concatenate((xyz, np.ones((len(xyz), 1))), axis=1) @ matrix
    depth = points[:, 3]
    front = np.abs(depth) > 1e-6
    ndc = points[:, :3] / np.where(front, depth, 1.0)[:, None]
    return ((ndc[:, 0] * 0.5 + 0.5) * camera.image_width,
            (ndc[:, 1] * 0.5 + 0.5) * camera.image_height, front)


def choose_seeds(host_xyz, host_indices, selected, max_frames=8):
    positives = set()
    negatives = set()
    views = 0
    per_view = []
    for camera, path in selected:
        mask = load_mask_map(path)
        if mask is None:
            continue
        u, v, front = project(camera, host_xyz)
        inside = front & (u >= 0) & (u < camera.image_width) & (v >= 0) & (v < camera.image_height)
        if inside.sum() < 10:
            continue
        uu = u[inside].astype(int)
        vv = v[inside].astype(int)
        values = mask[vv, uu]
        values = values[values >= 0]
        if not len(values):
            continue
        unique, counts = np.unique(values, return_counts=True)
        order = np.argsort(counts)[::-1]
        chosen = None
        for pos in order:
            mask_id = int(unique[pos])
            count = int(counts[pos])
            area = int((mask == mask_id).sum())
            if count < 10:
                continue
            if count >= 0.7 * int(inside.sum()):
                continue
            if area >= 0.25 * mask.size:
                continue
            chosen = (mask_id, count)
            break
        if chosen is None:
            continue
        mask_id, _ = chosen
        hit = inside.copy()
        hit[inside] = mask[vv, uu] == mask_id
        positive = host_indices[hit]
        negative = host_indices[inside & ~hit]
        if len(positive) < 10 or len(negative) < 10:
            continue
        positives.update(int(x) for x in positive)
        negatives.update(int(x) for x in negative)
        views += 1
        per_view.append({"frame": camera.image_name, "mask_id": int(mask_id),
                         "positive": int(len(positive)), "negative": int(len(negative))})
        if views >= max_frames:
            break
    return np.asarray(sorted(positives), dtype=np.int64), np.asarray(sorted(negatives), dtype=np.int64), per_view


def fit_direction(features: np.ndarray, positive: np.ndarray, negative: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler

    x = np.concatenate([features[positive], features[negative]], 0)
    y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    folds = min(5, max(2, int(min(y.sum(), (1 - y).sum()))))
    try:
        pred = cross_val_predict(
            LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
            xs, y, cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=0),
            method="decision_function", n_jobs=1,
        )
        auc = float(roc_auc_score(y, pred))
    except Exception:
        auc = 0.0
    model = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(xs, y)
    return model, scaler, auc


def cut_host(xyz: np.ndarray, features: np.ndarray, host: np.ndarray,
             positive: np.ndarray, negative: np.ndarray, model, scaler, seed: int = 0):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_flow
    from scipy.spatial import cKDTree

    host_xyz = xyz[host]
    host_features = features[host]
    host_pos = {int(v): i for i, v in enumerate(host.tolist())}
    pos = np.asarray([host_pos[int(v)] for v in positive if int(v) in host_pos], dtype=np.int64)
    neg = np.asarray([host_pos[int(v)] for v in negative if int(v) in host_pos], dtype=np.int64)
    if len(pos) < 3 or len(neg) < 3:
        return np.zeros(0, dtype=np.int64), {"error": "too_few_seeds"}
    # classifier decision per host point
    x = features[host]
    try:
        score = model.decision_function(scaler.transform(x))
    except Exception:
        pos_proto = features[positive].mean(0)
        neg_proto = features[negative].mean(0)
        pos_proto /= max(np.linalg.norm(pos_proto), 1e-8)
        neg_proto /= max(np.linalg.norm(neg_proto), 1e-8)
        score = features[host] @ pos_proto - features[host] @ neg_proto
    score = np.asarray(score, dtype=np.float64)
    n = len(host)
    source, sink = n, n + 1
    rr, cc, cap = [], [], []
    # unary: positive score -> sink, negative -> source
    for i, value in enumerate(score):
        if value > 0:
            rr.append(i); cc.append(sink); cap.append(int(1000 * value) + 1)
        else:
            rr.append(source); cc.append(i); cap.append(int(1000 * -value) + 1)
    for i in pos:
        rr.append(int(i)); cc.append(sink); cap.append(10**9)
    for i in neg:
        rr.append(source); cc.append(int(i)); cap.append(10**9)
    tree = cKDTree(host_xyz)
    dist, near = tree.query(host_xyz, k=9, workers=-1)
    for column in range(1, near.shape[1]):
        valid = np.isfinite(dist[:, column]) & (dist[:, column] <= 0.15)
        ii = np.flatnonzero(valid)
        jj = near[ii, column]
        cosine = np.einsum("ij,ij->i", host_features[ii], host_features[jj])
        weight = np.maximum((1000 * np.exp((cosine - 1.0) / 0.1) * np.exp(-dist[ii, column] / 0.1)).astype(np.int64), 1)
        rr.extend(ii.tolist()); cc.extend(jj.tolist()); cap.extend(weight.tolist())
        rr.extend(jj.tolist()); cc.extend(ii.tolist()); cap.extend(weight.tolist())
    graph = coo_matrix((np.asarray(cap, dtype=np.int64), (rr, cc)),
                       shape=(n + 2, n + 2)).tocsr()
    result = maximum_flow(graph, source, sink)
    residual = graph - result.flow
    seen = np.zeros(n + 2, dtype=bool); stack = [source]; seen[source] = True
    indptr, indices, data = residual.indptr, residual.indices, residual.data
    while stack:
        node = stack.pop()
        for offset in range(indptr[node], indptr[node + 1]):
            nxt = int(indices[offset])
            if data[offset] > 0 and not seen[nxt]:
                seen[nxt] = True; stack.append(nxt)
    selected = host[~seen[:n]]
    return selected, {"pos": int(len(pos)), "neg": int(len(neg)), "host": int(n)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--targets", type=Path, default=None,
                        help="JSON list of {instance,class}; derived from GT if absent")
    parser.add_argument("--max-targets", type=int, default=11)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from category_priors.evaluator import load_ground_truth_npz
    from tools.tail_recovery import build_args
    from postprocess import _load_cameras
    from tools.recovery_core import largest_component

    root = args.scene_root.resolve()
    xyz = load_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    features = load_features(root / args.features)
    if len(xyz) != len(features):
        raise SystemExit(f"xyz/feature count mismatch {len(xyz)} vs {len(features)}")
    labels = np.asarray(json.loads((args.predictions / "output.json").read_text())["point_labels"], dtype=np.int64)
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    summary = json.loads((args.gt / f"{args.scene}.json").read_text())
    classes = [str(c).lower() for c in summary.get("instance_classes", [])]
    from scipy.spatial import cKDTree
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    cameras = _load_cameras(build_args(root))
    selected = camera_mask_map(cameras, args.masks, args.frames)

    # derive absorbed targets from GT only for the oracle-target pilot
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
        host_points = np.flatnonzero(labels == host)
        cover = float(np.count_nonzero(labels[own] == host) / len(own))
        # baseline IoU against own
        best = 0.0
        for pred in np.unique(labels[own][labels[own] >= 0]):
            p = labels == pred
            inter = np.count_nonzero(p & (truth == inst))
            best = max(best, inter / max(np.count_nonzero(p | (truth == inst)), 1))
        if cover >= 0.5 and best < 0.25:
            targets.append({"instance": int(inst), "class": classes[inst - 1], "host": host,
                            "own": int(len(own)), "host_support": int(len(host_points)),
                            "baseline_iou": float(best), "host_cover": float(cover)})
    targets = sorted(targets, key=lambda r: (-r["host_support"], r["instance"]))[: args.max_targets]
    rows = []
    for target in targets:
        inst = int(target["instance"])
        host = int(target["host"])
        own = np.flatnonzero(truth == inst)
        host_points = np.flatnonzero(labels == host)
        pos, neg, per_view = choose_seeds(xyz[host_points], host_points, selected, args.frames)
        if len(pos) < 10 or len(neg) < 10:
            rows.append({**target, "status": "no_seed", "seed_views": len(per_view), "seed_auc": 0.0})
            continue
        model, scaler, auc = fit_direction(features, pos, neg)
        selected_host, cut_info = cut_host(xyz, features, host_points, pos, neg, model, scaler)
        if len(selected_host) < 3:
            rows.append({**target, "status": "empty_cut", "seed_views": len(per_view), "seed_auc": auc, "cut": cut_info})
            continue
        # largest connected component in host-local coordinates
        selected_host = selected_host[np.isin(selected_host, host_points)]
        local_points = xyz[selected_host]
        local_keep = largest_component(local_points, np.arange(len(local_points)), voxel=0.02)
        comp = selected_host[local_keep]
        pred = np.zeros(len(xyz), dtype=bool); pred[comp] = True
        eval_mask = np.zeros(len(xyz), dtype=bool); eval_mask[own] = True
        inter = int(np.count_nonzero(pred & eval_mask))
        union = int(np.count_nonzero(pred | eval_mask))
        iou = inter / max(union, 1)
        host_non_target = np.setdiff1d(host_points, own)
        damage = int(np.count_nonzero(pred[host_non_target])) / max(len(host_non_target), 1)
        rows.append({**target, "status": "cut", "seed_views": len(per_view),
                     "positive_seeds": int(len(pos)), "negative_seeds": int(len(neg)),
                     "seed_auc": round(float(auc), 4),
                     "cut_points": int(len(comp)), "iou": round(float(iou), 4),
                     "damage": round(float(damage), 4), "accepted": bool(iou >= 0.25 and damage <= 0.05),
                     "cut": cut_info, "views": per_view})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scene": args.scene, "targets": rows,
                                       "note": "oracle target selection from GT; seeds/classifier/cut do not use GT"},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"targets": len(rows), "cut": sum(r.get("status") == "cut" for r in rows),
                      "iou_ge_025": sum(float(r.get("iou", 0)) >= 0.25 for r in rows),
                      "accepted": sum(bool(r.get("accepted", False)) for r in rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
