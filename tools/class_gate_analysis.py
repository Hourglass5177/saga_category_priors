"""Can a gate decide when the fused class posterior is allowed to speak?

The unconditional fused class label is much worse than the semantic one on the
pipeline's own instances (28.1% vs 54.1% on GT-matched instances), and applying it
everywhere drops the overall mAP from 3.17% to 0.77%. The hypothesis behind this
tool is that fusion is not wrong, it is wrong *on fragments*: the size prior is
defined on whole objects, so a blob that is really one object should follow the
fused label while a merged surface patch should keep the semantic one.

Before rerunning the pipeline, this measures offline whether any gate threshold
separates those two cases: every GT-matched A0 instance gets a semantic label, a
fused label and a set of shape features, and the tool sweeps thresholds to report
how conditional accuracy compares with the two extremes.

    python tools/class_gate_analysis.py --output outputs/class-gate.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def shape_features(points: np.ndarray) -> dict:
    centred = points - points.mean(axis=0)
    covariance = centred.T @ centred / max(len(points), 1)
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1] + 1e-12
    return {"linearity": float((eigenvalues[0] - eigenvalues[1]) / eigenvalues[0]),
            "planarity": float((eigenvalues[1] - eigenvalues[2]) / eigenvalues[0]),
            "scattering": float(eigenvalues[2] / eigenvalues[0])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--predictions", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/full/a0"))
    parser.add_argument("--scenes", type=Path, default=Path("configs/baseline/phase1-scenes.json"))
    parser.add_argument("--priors", type=Path, default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--label-features", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/label_features.npy"))
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.class_posterior import ALIAS, class_posterior, gaussian_logpdf, load_fusion_priors
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from tools.scale_adaptive_cluster import CLASSES, SEMANTIC_PREFIX, read_ply_features

    priors = load_fusion_priors(args.priors)
    label_features = np.load(args.label_features)
    label_features = label_features / np.maximum(
        np.linalg.norm(label_features, axis=1, keepdims=True), 1e-8)
    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]

    rows = []
    for scene in scenes:
        root = args.saga_root / scene
        gt_path = args.gt / f"{scene}.npz"
        output = args.predictions / scene / "output.json"
        ply = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        semantic_ply = root / "saga/contrastive_feature_point_cloud.ply"
        if not (gt_path.is_file() and output.is_file() and ply.is_file() and semantic_ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        semantic = read_ply_features(semantic_ply, SEMANTIC_PREFIX)
        semantic = semantic / np.maximum(np.linalg.norm(semantic, axis=1, keepdims=True), 1e-8)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        category = np.full(len(xyz), -1, dtype=np.int64)
        category[mapped] = ground.semantic[nearest[mapped]]
        support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)

        payload = json.loads(output.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"])
        for instance_id in [int(key) for key in payload["instances"]]:
            own = np.flatnonzero(labels == instance_id)
            if len(own) < 30:
                continue
            values, counts = np.unique(truth[own], return_counts=True)
            best, best_gt = 0.0, -1
            for value, count in zip(values, counts):
                if value <= 0:
                    continue
                iou = count / (len(own) + int(support[value]) - count)
                if iou > best:
                    best, best_gt = iou, int(value)
            if best < args.iou or best_gt < 0:
                continue
            gt_labels = np.unique(category[truth == best_gt])
            gt_labels = gt_labels[gt_labels >= 0]
            if not len(gt_labels):
                continue
            gt_class = ALIAS.get(canonical[int(gt_labels[0])], canonical[int(gt_labels[0])])

            points = xyz[own]
            centred = points - points.mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            dims = np.sort((centred @ vt.T).max(axis=0) - (centred @ vt.T).min(axis=0))[::-1]
            prototype = semantic[own].mean(axis=0)
            prototype /= max(np.linalg.norm(prototype), 1e-8)
            similarity = label_features @ prototype
            semantic_class = CLASSES[int(similarity.argmax())]
            fused_class, _ = class_posterior(dims, prototype, label_features, priors,
                                             truncation=False)
            geometry = gaussian_logpdf(np.log(np.maximum(dims, 1e-4)), priors.mean,
                                       priors.covariance)[priors.prior_columns]
            feature = shape_features(points)
            rows.append({"scene": scene, "instance": instance_id, "gt": gt_class,
                         "semantic": ALIAS.get(semantic_class, semantic_class),
                         "fused": fused_class, "support": int(len(own)),
                         "semantic_raw": semantic_class,
                         "geometry_max": float(geometry.max()),
                         "log_support": float(np.log(len(own))),
                         **feature})
        print(f"{scene}: {len(rows)}", flush=True)

    if not rows:
        raise SystemExit("no matched instances")

    semantic_hit = np.array([row["semantic"] == row["gt"] for row in rows])
    fused_hit = np.array([row["fused"] == row["gt"] for row in rows])
    small = np.array([row["support"] < 1500 for row in rows])
    summary = {"matched_instances": len(rows), "small_instances": int(small.sum()),
               "semantic_accuracy": float(semantic_hit.mean()),
               "fused_accuracy": float(fused_hit.mean()),
               "semantic_accuracy_small": float(semantic_hit[small].mean()) if small.any() else None,
               "fused_accuracy_small": float(fused_hit[small].mean()) if small.any() else None,
               "agree": float(np.mean([row["semantic"] == row["fused"] for row in rows]))}

    def conditional(gate: np.ndarray) -> float:
        chosen = np.where(gate, fused_hit, semantic_hit)
        return float(chosen.mean())

    sweeps = {}
    for name, values, direction in (("scattering", [row["scattering"] for row in rows], "high"),
                                    ("planarity", [row["planarity"] for row in rows], "low"),
                                    ("log_support", [row["log_support"] for row in rows], "high")):
        array = np.asarray(values)
        points = {}
        for quantile in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9):
            threshold = float(np.quantile(array, quantile))
            gate = array >= threshold if direction == "high" else array <= threshold
            points[f"{quantile:.2f}"] = {"threshold": round(threshold, 4),
                                         "kept": int(gate.sum()),
                                         "accuracy": round(conditional(gate), 4)}
        sweeps[name] = points
    summary["sweeps"] = sweeps
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
