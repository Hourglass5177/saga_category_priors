"""Quantify cluster-level vs mask-level candidates for MaskClustering.

For each frozen target this reports three candidates:
  * cluster: the best MaskClustering cluster by IoU (current adapter output);
  * mask_oracle: the best single mask inside that cluster (selection upper bound);
  * mask_size: the mask chosen by the class-size prior alone (deployable-ish,
    with the GT class used only for this diagnostic).

Ground truth is read only to score; it is never used to build candidates.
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


def _stats(members, own):
    mask = np.zeros(len(own), dtype=bool)
    mask[np.asarray(members, dtype=np.int64)] = True
    shared = int((mask & own).sum())
    union = int(mask.sum() + own.sum() - shared)
    return shared / max(union, 1), shared / max(int(own.sum()), 1), shared / max(int(mask.sum()), 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clusters", type=Path, required=True,
                        help="directory holding <scene>_amg_tuned.json")
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True,
                        help="directory holding <scene>/ frame masks")
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.class_posterior import (ALIAS, gaussian_logpdf,
                                                 load_fusion_priors)
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy, normalize_label
    from tools.mc_backprojection import MaskSequence

    priors = load_fusion_priors(args.priors)
    prior_names = [str(name).lower() for name in priors.names]
    canonical = [str(name) for name in load_taxonomy().canonical_classes]
    frozen = [t for t in json.loads(args.targets.read_text(encoding="utf-8"))["targets"]
              if t["status"] == "keep" and t["scene"] in set(args.scenes)]
    rows = []
    for scene in args.scenes:
        clusters_path = args.clusters / f"{scene}_amg_tuned.json"
        if not clusters_path.is_file():
            continue
        clusters = json.loads(clusters_path.read_text(encoding="utf-8"))["clusters"]
        xyz = load_ply_xyz(args.saga_root / scene / "output_models/point_cloud/"
                           "iteration_30000/scene_point_cloud.ply")
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        dataset = MaskSequence(scene, args.saga_root, args.masks / scene,
                               factor=1, min_support=40, max_mask_area=0.10,
                               priority="small")
        mask_cache = {frame: dataset.mask_info(frame)[0] for frame in dataset.frame_list}
        for target in [t for t in frozen if t["scene"] == scene]:
            own = truth == target["instance"]
            cls = normalize_label(target["class"])
            prior_name = ALIAS.get(cls, cls)
            prior_index = prior_names.index(prior_name) if prior_name in prior_names else None
            best_cluster = None
            mask_rows = []
            for cluster in clusters:
                cluster_members = np.asarray(cluster["members"], dtype=np.int64)
                cluster_stats = _stats(cluster_members, own)
                if best_cluster is None or cluster_stats[0] > best_cluster["stats"][0]:
                    best_cluster = {"cluster": cluster, "stats": cluster_stats}
                for frame, mask_id in cluster["masks"]:
                    members = mask_cache.get(frame, {}).get(int(mask_id))
                    if not members:
                        continue
                    stats = _stats(np.asarray(sorted(members)), own)
                    points = xyz[np.asarray(sorted(members), dtype=np.int64)]
                    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
                    if len(points) >= 3:
                        centred = points - points.mean(axis=0)
                        axes = np.linalg.svd(centred, full_matrices=False)[2]
                        projected = centred @ axes.T
                        dims = np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]
                    else:
                        dims = np.zeros(3, dtype=np.float64)
                    log_dims = np.log(np.maximum(dims, 1e-4))
                    size_score = (float(gaussian_logpdf(log_dims, priors.mean, priors.covariance)[prior_index])
                                  if prior_index is not None else 0.0)
                    mask_rows.append({"frame": frame, "mask": int(mask_id),
                                      "support": len(members), "extent": round(extent, 4),
                                      "iou": stats[0], "coverage": stats[1],
                                      "purity": stats[2], "size_score": size_score})
            if best_cluster is None:
                continue
            cluster = best_cluster["cluster"]
            cluster_stats = best_cluster["stats"]
            masks = [row for row in mask_rows
                     if (row["frame"], row["mask"]) in
                     {(str(frame), int(mask_id)) for frame, mask_id in cluster["masks"]}]
            oracle = max(masks, key=lambda row: row["iou"]) if masks else None
            size_choice = max(masks, key=lambda row: row["size_score"]) if masks else None
            rows.append({
                "scene": scene, "instance": int(target["instance"]),
                "class": target["class"], "support": int(own.sum()),
                "cluster": {"id": cluster["id"], "iou": round(cluster_stats[0], 4),
                            "coverage": round(cluster_stats[1], 4),
                            "purity": round(cluster_stats[2], 4)},
                "mask_oracle": oracle,
                "mask_size": size_choice,
                "masks": len(masks),
            })
    usable = lambda row: (row is not None and row["purity"] >= 0.5
                          and row["coverage"] >= 0.05)
    summary = {
        "targets": len(rows),
        "cluster_hit25": sum(1 for row in rows if row["cluster"]["iou"] >= 0.25),
        "cluster_usable": sum(1 for row in rows if usable({
            "purity": row["cluster"]["purity"], "coverage": row["cluster"]["coverage"]})),
        "oracle_hit25": sum(1 for row in rows if row["mask_oracle"] and row["mask_oracle"]["iou"] >= 0.25),
        "oracle_usable": sum(1 for row in rows if usable(row["mask_oracle"])),
        "size_hit25": sum(1 for row in rows if row["mask_size"] and row["mask_size"]["iou"] >= 0.25),
        "size_usable": sum(1 for row in rows if usable(row["mask_size"])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
