"""Where does each small GT object get lost in the teacher pipeline? (CPU, read-only)

For every evaluable small GT instance (SAGA20 class, >= 100 vertices, PCA-OBB diagonal
<= the frozen 0.886 m threshold), GT vertices are mapped to their nearest Gaussian within
5 cm -- the evaluator's own rule (``category_priors.evaluator.map_gaussians_to_gt``) -- and
the object's best vertex-domain IoU is measured against the labels of every recorded
postprocess stage (``stage_trace.npz``):

    global_full_assignment   global HDBSCAN on the uniform 10k sample + centre assignment
    other_class_candidates   other_classes branch (B1 only)
    merged_partition         global + branch, before the 256-NN vote
    post_global_knn          after the 256-nearest-neighbour majority vote
    post_filter              after the < 10 point filter
    final_internal_labels    final labels
    exported                 exported instances (class vote >= 0.3, SAGA20 class)

An object is "formed" at a stage if some label reaches IoU >= 0.25. The first stage
where it stops being formed is its loss point; an object never formed is attributed to

    undersampled  fewer than ``min_cluster_size`` uniform samples expected on it
    absorbed      a single label covers >= 50 % of its vertices (host)
    scattered     otherwise (split across labels / background)

``--semantic`` asks why the semantic other_classes branch (B1) did not form it: share of
the object's Gaussians whose semantic feature passes the branch's class selection
(cosine >= 0.7 to the class text feature), the size of that class selection in the scene,
and the object's expected share of the branch's 5000-point HDBSCAN sample.

``--features`` additionally measures, at gate scales q in [0, 1] (quantile space; the
pipeline queries q = 1.0), how separable the object's Gaussians are from Gaussians within
``--ring`` metres of it: AUC of cosine similarity to the object's mean feature. This tests
whether a finer query scale would let the object form at all.

    python tools/small_object_funnel.py --gt <gt_dir> --run <run>/b1 --work <run>/work \
        --saga-root <run>/saga_root --scenes <run>/scenes.json --features --output funnel.json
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

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
STAGES = ("global_full_assignment", "other_class_candidates", "merged_partition",
          "post_global_knn", "post_filter", "final_internal_labels", "exported")
FORMED_IOU = 0.25
SCALES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def best_label_iou(vertex_labels: np.ndarray, gt_mask: np.ndarray) -> tuple[float, int, float]:
    """Best IoU of any label >= 0 with ``gt_mask`` (vertex domain).

    Returns (best IoU, best label, fraction of GT vertices held by the largest label).
    """
    inside = vertex_labels[gt_mask]
    inside = inside[inside >= 0]
    if not len(inside):
        return 0.0, -1, 0.0
    labels, counts = np.unique(inside, return_counts=True)
    best, best_label = 0.0, -1
    gt_size = int(gt_mask.sum())
    for label, inter in zip(labels, counts):
        union = gt_size + int(np.count_nonzero(vertex_labels == label)) - int(inter)
        iou = inter / union
        if iou > best:
            best, best_label = float(iou), int(label)
    return best, best_label, float(counts.max() / gt_size)


def classify(stages: dict[str, float], host_fraction: float, expected_samples: float,
             min_cluster: int) -> str:
    """First stage where a formed object stops being formed, or why it never formed."""
    upstream = [name for name in ("global_full_assignment", "other_class_candidates")
                if stages.get(name) is not None]
    if not any(stages[name] >= FORMED_IOU for name in upstream):
        if expected_samples < min_cluster:
            return "never:undersampled"
        if host_fraction >= 0.5:
            return "never:absorbed"
        return "never:scattered"
    for name in ("merged_partition", "post_global_knn", "post_filter",
                 "final_internal_labels", "exported"):
        if stages[name] < FORMED_IOU:
            return f"lost:{name}"
    return "formed"


def scale_separability(features: np.ndarray, gate_weight: np.ndarray, gate_bias: np.ndarray,
                       inside: np.ndarray, ring: np.ndarray) -> dict[str, float]:
    """AUC (object vs ring) of cosine similarity to the object's mean feature per scale."""
    from sklearn.metrics import roc_auc_score

    base = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    result = {}
    for q in SCALES:
        gate = 1.0 / (1.0 + np.exp(-(gate_weight[:, 0] * q + gate_bias)))
        conditioned = base * gate
        conditioned /= np.maximum(np.linalg.norm(conditioned, axis=1, keepdims=True), 1e-12)
        centre = conditioned[inside].mean(axis=0)
        centre /= max(np.linalg.norm(centre), 1e-12)
        scores = np.concatenate([conditioned[inside] @ centre, conditioned[ring] @ centre])
        truth = np.concatenate([np.ones(len(inside)), np.zeros(len(ring))])
        result[f"{q:.2f}"] = round(float(roc_auc_score(truth, scores)), 4)
    return result


def load_features(path: Path, prefix: str = "f_") -> np.ndarray:
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"]
    names = sorted((p.name for p in vertex.properties if p.name.startswith(prefix)),
                   key=lambda name: int(name.split("_")[-1]))
    return np.column_stack([np.asarray(vertex[name], dtype=np.float32) for name in names])


def analyse_scene(scene: str, args, taxonomy, small_diag: float) -> list[dict]:
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal

    coords, gt = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
    xyz = load_ply_xyz(args.saga_root / scene / PLY)
    tree = cKDTree(xyz)
    distance, nearest = tree.query(coords, k=1, distance_upper_bound=args.radius, workers=-1)
    mapped = np.isfinite(distance) & (nearest < len(xyz))
    nearest = np.where(mapped, nearest, -1)

    trace = np.load(args.run / scene / "stage_trace.npz")
    output = json.loads((args.run / scene / "output.json").read_text(encoding="utf-8"))
    exported = np.asarray(output["point_labels"], dtype=np.int64)
    classes = {int(k): str(v.get("class", "")).strip().lower()
               for k, v in output["instances"].items() if int(k) >= 0}
    exported = np.where(np.isin(exported, list(classes)), exported, -1)
    arrays = {name: (trace[name] if name in trace.files else None) for name in STAGES[:-1]}
    arrays["exported"] = exported
    if arrays["other_class_candidates"] is not None and (arrays["other_class_candidates"] < 0).all():
        arrays["other_class_candidates"] = None  # B0: branch disabled

    def vertex_labels(per_gaussian: np.ndarray) -> np.ndarray:
        labels = np.full(len(coords), -1, dtype=np.int64)
        labels[mapped] = per_gaussian[nearest[mapped]]
        return labels

    per_stage = {name: vertex_labels(array) for name, array in arrays.items() if array is not None}
    core = trace["global_sample_core"]

    features = gate_w = gate_b = None
    if args.features:
        import torch

        features = load_features(args.work / scene / "contrastive_feature_point_cloud.ply")
        state = torch.load(args.work / scene / "scale_gate.pt", map_location="cpu")
        gate_w = state["0.weight"].numpy().astype(np.float64)
        gate_b = state["0.bias"].numpy().astype(np.float64)

    semantic = None
    if args.semantic:
        from postprocess import DEFAULT_CLASSES, DEFAULT_OTHER_CLASSES
        import torch

        sem = load_features(args.work / scene / "contrastive_feature_point_cloud.ply", prefix="sf_")
        sem /= np.maximum(np.linalg.norm(sem, axis=1, keepdims=True), 1e-12)
        label_features = torch.load(args.work / scene / "labels" / "label_features.pt",
                                    map_location="cpu").float().numpy()
        semantic = {}
        for name in DEFAULT_OTHER_CLASSES:
            if name in DEFAULT_CLASSES:
                similarity = sem @ label_features[list(DEFAULT_CLASSES).index(name)]
                semantic[name] = similarity >= args.branch_similarity

    names = [name.lower() for name in taxonomy.canonical_classes]
    records = []
    for class_id, class_name in enumerate(names):
        class_mask = gt.semantic == class_id
        for instance_id in np.unique(gt.instance[class_mask]):
            if instance_id < 0:
                continue
            gt_mask = class_mask & (gt.instance == instance_id)
            if int(gt_mask.sum()) < args.min_region_size:
                continue
            diagonal = obb_diagonal(coords[gt_mask])
            if diagonal > small_diag:
                continue
            gaussians = np.unique(nearest[gt_mask & mapped])
            support = int(len(gaussians))
            stages = {}
            host_fraction = 0.0
            for name in STAGES:
                if name not in per_stage:
                    stages[name] = None
                    continue
                iou, label, largest = best_label_iou(per_stage[name], gt_mask)
                stages[name] = round(iou, 4)
                if name == "global_full_assignment":
                    host_fraction = largest
            iou_named = 0.0
            if "exported" in per_stage:
                named = per_stage["exported"].copy()
                named[~np.isin(named, [k for k, v in classes.items() if v == class_name])] = -1
                iou_named = best_label_iou(named, gt_mask)[0]
            expected = support * args.sample_num / len(xyz)
            record = {
                "scene": scene, "class": class_name, "gt_instance": int(instance_id),
                "vertices": int(gt_mask.sum()), "gaussians": support,
                "diag_m": round(diagonal, 3), "expected_samples": round(expected, 2),
                "core_samples": int(np.count_nonzero(core[gaussians] >= 0)) if support else 0,
                "host_fraction_global": round(host_fraction, 3),
                "iou": stages, "iou_exported_named": round(float(iou_named), 4),
            }
            record["verdict"] = classify(stages, host_fraction, expected,
                                         args.min_cluster_size)
            if semantic is not None and class_name in semantic and support:
                chosen = semantic[class_name]
                selected = int(chosen.sum())
                on_object = int(chosen[gaussians].sum())
                record["branch_selected_frac"] = round(on_object / support, 3)
                record["branch_class_selected"] = selected
                record["branch_expected_samples"] = round(
                    on_object * min(1.0, args.branch_sample_num / max(selected, 1)), 2)
            if features is not None and support >= 5:
                centre = xyz[gaussians].mean(axis=0)
                extent = np.linalg.norm(xyz[gaussians] - centre, axis=1).max()
                ring = np.asarray(tree.query_ball_point(centre, extent + args.ring), dtype=np.int64)
                ring = np.setdiff1d(ring, gaussians)
                rng = np.random.default_rng(0)
                if len(ring) > 5000:
                    ring = rng.choice(ring, 5000, replace=False)
                inside = gaussians if support <= 5000 else rng.choice(gaussians, 5000, replace=False)
                if len(ring) >= 5:
                    record["separability_auc"] = scale_separability(
                        features, gate_w, gate_b, inside, ring)
            records.append(record)
    return records


def summarise(records: list[dict]) -> dict:
    from collections import Counter

    verdicts = Counter(record["verdict"] for record in records)
    summary = {"objects": len(records), "verdicts": dict(verdicts.most_common())}
    with_auc = [r for r in records if "separability_auc" in r]
    if with_auc:
        summary["mean_auc_by_scale"] = {
            q: round(float(np.mean([r["separability_auc"][q] for r in with_auc])), 4)
            for q in with_auc[0]["separability_auc"]}
        best = Counter(max(r["separability_auc"], key=r["separability_auc"].get)
                       for r in with_auc)
        summary["best_scale_histogram"] = dict(sorted(best.items()))
        summary["auc_at_1_below_0p7"] = sum(r["separability_auc"]["1.00"] < 0.7 for r in with_auc)
        summary["auc_best_below_0p7"] = sum(max(r["separability_auc"].values()) < 0.7
                                            for r in with_auc)
    with_branch = [r for r in records if "branch_selected_frac" in r]
    if with_branch:
        summary["branch"] = {
            "objects": len(with_branch),
            "selected_frac_ge_0p5": sum(r["branch_selected_frac"] >= 0.5 for r in with_branch),
            "selected_frac_lt_0p1": sum(r["branch_selected_frac"] < 0.1 for r in with_branch),
            "expected_samples_ge_5": sum(r["branch_expected_samples"] >= 5 for r in with_branch),
            "median_class_selected": int(np.median([r["branch_class_selected"] for r in with_branch])),
        }
    for bucket, (low, high) in {"<300": (0, 300), "300-1500": (300, 1500),
                                ">=1500": (1500, 10 ** 9)}.items():
        members = [r for r in records if low <= r["gaussians"] < high]
        summary[f"gaussians_{bucket}"] = {
            "objects": len(members),
            "formed": sum(r["verdict"] == "formed" for r in members),
            "verdicts": dict(Counter(r["verdict"] for r in members).most_common())}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="<run>/b0 or <run>/b1")
    parser.add_argument("--work", type=Path, default=None, help="<run>/work (features)")
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--branch-similarity", type=float, default=0.7)
    parser.add_argument("--branch-sample-num", type=int, default=5000)
    parser.add_argument("--ring", type=float, default=0.3)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-region-size", type=int, default=100)
    parser.add_argument("--sample-num", type=int, default=10000)
    parser.add_argument("--min-cluster-size", type=int, default=10)
    args = parser.parse_args()
    if (args.features or args.semantic) and args.work is None:
        parser.error("--features/--semantic need --work")

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.taxonomy import load_taxonomy

    taxonomy = load_taxonomy()
    small_diag = load_evaluation_strata().small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    records = []
    for scene in scenes:
        if not (args.run / scene / "stage_trace.npz").is_file():
            print(f"skip {scene}: no stage trace", file=sys.stderr)
            continue
        records.extend(analyse_scene(scene, args, taxonomy, small_diag))
        print(f"{scene}: {sum(r['scene'] == scene for r in records)} small GT", flush=True)
    payload = {"run": str(args.run), "small_diag_m": small_diag,
               "summary": summarise(records), "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
