"""Describe the residual blocks the pipeline actually produces, not synthetic ones.

The fragment model was fitted on connected pieces cut out of complete ground-truth objects.
Those pieces are not what the clusterer leaves behind: real residuals are shaped by camera
visibility, mask boundaries, gaussian density and the competition between clusters. Fitting on
the synthetic version and testing on the real one is a train/test mismatch.

This tool records one row per real residual block on the development scenes, with ground truth
attached *after the fact* for supervision only. Nothing here is used at inference time.

    python tools/residual_dataset.py --scenes ../scratch/dev_space.json \
        --predictions ../outputs/all70 --output ../outputs/residual_dev.json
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

from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from category_priors.taxonomy import load_taxonomy  # noqa: E402
from tools.noise_rescue import ordered_blobs  # noqa: E402
from tools.seed_proposer import pca_extents  # noqa: E402
from tools.target_eval import _vertex_instance_classes  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def planarity(points: np.ndarray) -> float:
    """1 - (l2 - l3) / l1 on the block's own PCA: high means a flat sheet, low means a rod."""
    if len(points) < 4:
        return 0.0
    centred = points - points.mean(axis=0)
    values = np.linalg.eigvalsh(np.cov(centred.T))
    values = np.sort(np.maximum(values, 1e-12))[::-1]
    return float(1.0 - (values[1] - values[2]) / values[0])


def connectivity(points: np.ndarray, link: float) -> float:
    """Largest connected component's share of the block: 1 is one lump, low is scattered."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if len(points) < 2:
        return 1.0
    pairs = cKDTree(points).query_pairs(link, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points), len(points)))
    count, labels = connected_components(graph, directed=False)
    return float(np.bincount(labels).max() / len(points))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--link", type=float, default=0.03)
    parser.add_argument("--min-points", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    classes = [str(name) for name in load_taxonomy().canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = []
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        gt_path = args.gt / f"{scene}.npz"
        if not source.is_file() or not gt_path.is_file():
            continue
        labels = np.asarray(json.loads(source.read_text())["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, classes)
        full_extent = {}
        for instance in gt_classes:
            members = np.flatnonzero(truth == instance)
            if len(members) >= 20:
                full_extent[int(instance)] = float(np.max(pca_extents(xyz[members])))

        noise = np.flatnonzero(labels < 0)
        for index, local in enumerate(ordered_blobs(xyz[noise], args.link, args.min_points)):
            members = noise[local]
            points = xyz[members]
            extents = np.sort(pca_extents(points))[::-1]
            inside = truth[members]
            best, best_overlap = -1, 0.0
            for instance in np.unique(inside[inside > 0]).tolist():
                overlap = float(np.mean(inside == instance))
                if overlap > best_overlap:
                    best, best_overlap = int(instance), overlap
            coverage = 0.0
            if best > 0:
                own = truth == best
                coverage = float(np.count_nonzero(own[members]) / max(own.sum(), 1))
            rows.append({
                "scene": scene, "blob": index,
                "support": int(len(members)),
                "aspect": round(float(extents[0] / max(extents[1], 1e-6)), 3),
                "residual_extent": round(float(extents[0]), 4),
                "planarity": round(planarity(points), 4),
                "connectivity": round(connectivity(points, args.link), 4),
                "gt_instance": best,
                "gt_class": gt_classes.get(best) if best > 0 else None,
                "purity": round(best_overlap, 4),
                "coverage": round(coverage, 4),
                "full_extent": round(full_extent.get(best, 0.0), 4),
                "in_vocab": bool(best > 0 and gt_classes.get(best) in set(classes))})
        print(f"{scene}: 累计 {len(rows)} 块", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"link": args.link, "min_points": args.min_points,
                                       "rows": rows}, ensure_ascii=False), encoding="utf-8")
    real = [row for row in rows if row["purity"] >= 0.6 and row["in_vocab"]]
    print(json.dumps({"blocks": len(rows), "purity>=0.6且词表内": len(real),
                      "classes": len({row["gt_class"] for row in real})}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
