"""Can a learned selector pick the right seed among hundreds of mask candidates?

The measured state before this tool: given the *ground-truth* best seed, growing it
recovers 4 of 6 probe objects; given automatic selection, it recovers 0 of 6. The
candidates are therefore present and the growth is adequate -- what fails is choosing
which candidate to grow. Heuristic scores tried so far (support, compactness, size
plausibility as objectness, semantic margin) do not separate good seeds from bad.

This tool turns the choice into a supervised problem and evaluates it honestly with
**scene-grouped** cross-validation: features are computed per lifted AMG mask
candidate, the label is whether that candidate overlaps some GT instance at
IoU >= 0.25, and the split is by physical scene so no scene appears in both halves.

    python tools/seed_selector.py --output outputs/seed-selector.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from category_priors.class_posterior import load_fusion_priors  # noqa: E402


def candidate_features(xyz, features, semantic, members, label_features, priors, frames,
                       sam_quality=None, reobservations=0.0):
    from tools.auto_tail_recovery import components_ratio
    from category_priors.class_posterior import gaussian_logpdf

    points = xyz[members]
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    connectivity = components_ratio(points)
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    dims = np.sort((centred @ vt.T).max(axis=0) - (centred @ vt.T).min(axis=0))[::-1]
    log_dims = np.log(np.maximum(dims, 1e-4))
    geometry = gaussian_logpdf(log_dims, priors.mean, priors.covariance)[priors.prior_columns]
    prototype = semantic[members].mean(axis=0)
    prototype = prototype / max(np.linalg.norm(prototype), 1e-8)
    similarity = (label_features @ prototype)[priors.semantic_columns]
    ordered = np.sort(similarity)[::-1]
    # local PCA shape: surfaces are planar, objects are not
    covariance = centred.T @ centred / max(len(points), 1)
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1] + 1e-12
    linearity = float((eigenvalues[0] - eigenvalues[1]) / eigenvalues[0])
    planarity = float((eigenvalues[1] - eigenvalues[2]) / eigenvalues[0])
    scattering = float(eigenvalues[2] / eigenvalues[0])
    quality = sam_quality or {}
    return {
        "log_support": float(np.log(max(len(members), 1))),
        "extent": extent,
        "connectivity": connectivity,
        "log_extent": float(np.log(max(extent, 1e-3))),
        "geometry_max": float(geometry.max()),
        "geometry_mean": float(geometry.mean()),
        "semantic_max": float(ordered[0]),
        "semantic_margin": float(ordered[0] - ordered[1]),
        "frames": float(len(frames)),
        "reobservations": float(reobservations),
        "compactness": float(len(members) / max(extent ** 3, 1e-6)),
        "linearity": linearity,
        "planarity": planarity,
        "scattering": scattering,
        # SAM's own judgement that this region is one object
        "sam_iou": float(quality.get("predicted_iou", 0.0)),
        "sam_stability": float(quality.get("stability", 0.0)),
        "mask_area": float(quality.get("area", 0.0)),
    }


FEATURE_ORDER = ("log_support", "log_extent", "connectivity", "geometry_max",
                 "geometry_mean", "semantic_max", "semantic_margin", "frames", "compactness",
                 "linearity", "planarity", "scattering", "reobservations",
                 "sam_iou", "sam_stability", "mask_area")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/amg3d_nomerge"))
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--scenes", type=Path, default=Path("configs/baseline/phase1-scenes.json"))
    parser.add_argument("--priors", type=Path, default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--label-features", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/label_features.npy"))
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--amg-masks", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/amg_masks"),
                        help="directory holding the per-frame SAM scores written by run_amg.py")
    parser.add_argument("--focus-support", type=int, default=0,
                        help="only count a seed as positive when the matched GT has fewer Gaussians than this")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from tools.scale_adaptive_cluster import SEMANTIC_PREFIX, read_ply_features

    priors = load_fusion_priors(args.priors)
    label_features = np.load(args.label_features)
    label_features = label_features / np.maximum(
        np.linalg.norm(label_features, axis=1, keepdims=True), 1e-8)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]

    rows = []
    per_scene_scores: dict[str, np.ndarray] = {}
    for scene in scenes:
        candidate_path = args.candidates / f"{scene}.json"
        gt_path = args.gt / f"{scene}.npz"
        root = args.saga_root / scene
        ply = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (candidate_path.is_file() and gt_path.is_file() and ply.is_file()):
            continue
        payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        xyz = load_ply_xyz(ply)
        semantic = read_ply_features(root / "saga/contrastive_feature_point_cloud.ply", SEMANTIC_PREFIX)
        semantic = semantic / np.maximum(np.linalg.norm(semantic, axis=1, keepdims=True), 1e-8)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)
        scene_scores = np.full(len(payload["candidates"]), -1.0)
        score_cache: dict[str, np.ndarray] = {}
        # how many *other frames* independently proposed substantially the same region
        candidates = payload["candidates"]
        inverted: dict[int, list[int]] = {}
        for position, entry in enumerate(candidates):
            for member in entry["members"]:
                inverted.setdefault(int(member), []).append(position)
        reobservations = np.zeros(len(candidates), dtype=np.float32)
        for position, entry in enumerate(candidates):
            members = entry["members"]
            if len(members) < args.min_support:
                continue
            shared: dict[int, int] = {}
            for member in members:
                for other in inverted[int(member)]:
                    if other != position:
                        shared[other] = shared.get(other, 0) + 1
            reobservations[position] = sum(
                1 for other, count in shared.items()
                if count / len(members) >= 0.5 and candidates[other].get("frame") != entry.get("frame"))
        for candidate_index, candidate in enumerate(payload["candidates"]):
            members = np.asarray(candidate["members"], dtype=np.int64)
            if len(members) < args.min_support:
                continue
            quality = None
            frame = candidate.get("frame")
            mask_index = candidate.get("mask")
            if frame is not None and mask_index is not None:
                if frame not in score_cache:
                    score_path = args.amg_masks / scene / f"{frame}.scores.npy"
                    score_cache[frame] = np.load(score_path) if score_path.is_file() else None
                table = score_cache[frame]
                if table is not None and 0 <= int(mask_index) < len(table):
                    quality = {"predicted_iou": float(table[int(mask_index), 0]),
                               "stability": float(table[int(mask_index), 1]),
                               "area": float(candidate.get("area", 0.0))}
            feature = candidate_features(xyz, None, semantic, members, label_features,
                                         priors, candidate.get("frames", []), quality,
                                         reobservations=float(reobservations[candidate_index]))
            values, counts = np.unique(truth[members], return_counts=True)
            # A seed is good when it is *mostly* one object, not when it already covers
            # the whole instance: raw mask lifts are small, so IoU is the wrong label.
            purity, coverage, best_gt = 0.0, 0.0, -1
            for value, count in zip(values, counts):
                if value <= 0:
                    continue
                candidate_purity = count / len(members)
                candidate_coverage = count / int(support[value])
                if candidate_purity > purity:
                    purity, coverage, best_gt = candidate_purity, candidate_coverage, int(value)
            feature["scene"] = scene
            feature["index"] = candidate_index
            feature["purity"] = round(float(purity), 3)
            feature["coverage"] = round(float(coverage), 3)
            feature["gt_support"] = int(support[best_gt]) if best_gt > 0 else 0
            tail_focus = args.focus_support <= 0 or feature["gt_support"] < args.focus_support
            feature["good"] = bool(purity >= 0.7 and coverage >= 0.05 and tail_focus)
            rows.append(feature)
        print(f"{scene}: {len(rows)}", flush=True)

    if not rows:
        raise SystemExit("no candidates collected")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features = np.array([[row[key] for key in FEATURE_ORDER] for row in rows])
    labels = np.array([row["good"] for row in rows])
    scene_ids = np.array([row["scene"] for row in rows])
    unique_scenes = sorted(set(scene_ids))
    folds = [unique_scenes[i::5] for i in range(5)]

    scores = np.zeros(len(rows))
    for fold in folds:
        test = np.isin(scene_ids, fold)
        if not test.any() or test.all():
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        model.fit(features[~test], labels[~test])
        scores[test] = model.predict_proba(features[test])[:, 1]

    for row, score in zip(rows, scores):
        row["score"] = round(float(score), 5)
    summary = {"candidates": len(rows), "positives": int(labels.sum()),
               "base_rate": round(float(labels.mean()), 4),
               "auc": round(float(roc_auc_score(labels, scores)), 4)}
    # per-scene top-K evaluation
    for k in (1, 2, 4, 8):
        hits = 0
        kept = 0
        for scene in unique_scenes:
            index = np.flatnonzero(scene_ids == scene)
            if not len(index):
                continue
            best = index[np.argsort(-scores[index])[:k]]
            kept += len(best)
            hits += int(labels[best].sum())
        summary[f"precision_top{k}"] = round(hits / max(kept, 1), 4)
        summary[f"recall_top{k}"] = round(hits / max(int(labels.sum()), 1), 4)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    score_dir = args.output.parent / "seed-scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    # one score per candidate, in the same order as the candidates file, so the
    # recovery tool can rank seeds without re-deriving features
    by_scene: dict[str, list] = {}
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row)
    for scene, scene_rows in by_scene.items():
        candidate_path = args.candidates / f"{scene}.json"
        if not candidate_path.is_file():
            continue
        count = len(json.loads(candidate_path.read_text(encoding="utf-8"))["candidates"])
        array = np.full(count, -1.0)
        for row in scene_rows:
            array[int(row["index"])] = float(row["score"])
        np.save(score_dir / f"{scene}.npy", array)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows,
                                       "features": list(FEATURE_ORDER)},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
