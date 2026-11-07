"""Is the 5 cm Gaussian-to-mesh association actually inflating small GT instances?

The claim under test is that mapping each Gaussian to its nearest mesh vertex within
5 cm makes a cup's GT instance bigger than the cup. The earlier comparison could not
settle it: it put ScanNet instances on one side and ScanNet++ annotations on the other,
used a PCA extent for one and an exponentiated mean for the other, and compared
different objects. This tool keeps everything else fixed and changes only the radius:

    same instances, same box algorithm, same coordinate frame
    mesh instance  ->  mapped Gaussians at 1 cm, 2 cm, 5 cm

If the 5 cm support is much larger than the 1 cm support while the mesh extent stays
put, the extra Gaussians are the contamination; if the three supports have similar
extents, the association is not inflating anything and the size gap between datasets
has another cause.

    python tools/mapping_radius_audit.py --scenes-config scales48.json \
        --output outputs/mapping-radius.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
TARGET_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")


def pca_extents(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.zeros(3)
    centred = points - points.mean(axis=0)
    axes = np.linalg.svd(centred, full_matrices=False)[2]
    projected = centred @ axes.T
    return np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes-config", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--radii", nargs="+", type=float, default=[0.01, 0.02, 0.05])
    parser.add_argument("--classes", nargs="+", default=list(TARGET_CLASSES))
    parser.add_argument("--max-per-class", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy

    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]
    scenes = json.loads(args.scenes_config.read_text(encoding="utf-8"))["scenes"]
    radii = sorted(set(args.radii))

    rows = []
    per_class_count: dict[str, int] = defaultdict(int)
    for scene in scenes:
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        for instance_id in np.unique(ground.instance):
            if instance_id <= 0:
                continue
            members = ground.instance == instance_id
            labelled = members & (ground.semantic >= 0)
            if not labelled.any():
                continue
            name = canonical[int(np.bincount(ground.semantic[labelled]).argmax())]
            if name not in args.classes:
                continue
            if per_class_count[name] >= args.max_per_class:
                continue
            mesh_extents = pca_extents(coords[members])
            entry = {"scene": scene, "instance": int(instance_id), "class": name,
                     "mesh_vertices": int(members.sum()),
                     "mesh_extents": mesh_extents.round(4).tolist()}
            for radius in radii:
                distance, nearest = cKDTree(coords).query(
                    xyz, k=1, distance_upper_bound=radius, workers=-1)
                mapped = np.isfinite(distance)
                # cKDTree reports len(coords) for the points it could not reach
                nearest = np.where(mapped, nearest, 0)
                keep = mapped & (ground.instance[nearest] == instance_id)
                support = int(keep.sum())
                extents = pca_extents(xyz[keep]) if support >= 3 else np.zeros(3)
                entry[f"support_{radius}"] = support
                entry[f"extents_{radius}"] = extents.round(4).tolist()
            rows.append(entry)
            per_class_count[name] += 1

    if not rows:
        raise SystemExit("no instances matched the requested classes")

    summary: dict[str, dict] = {}
    for radius in radii:
        diagonal = np.array([np.linalg.norm(row[f"extents_{radius}"]) for row in rows])
        mesh_diagonal = np.array([np.linalg.norm(row["mesh_extents"]) for row in rows])
        support = np.array([row[f"support_{radius}"] for row in rows])
        ratio = diagonal / np.maximum(mesh_diagonal, 1e-6)
        summary[str(radius)] = {
            "instances_with_support": int((support >= 3).sum()),
            "median_support": float(np.median(support)),
            "median_diagonal_m": float(np.median(diagonal)),
            "median_ratio_to_mesh": float(np.median(ratio)),
            "p90_ratio_to_mesh": float(np.percentile(ratio, 90)),
        }
    report = {
        "instances": len(rows),
        "per_class": dict(sorted(per_class_count.items())),
        "radii": radii,
        "summary": summary,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{len(rows)} instances of {sorted(per_class_count)}")
    print(f"{'radius':>7s} {'support':>8s} {'diag(m)':>8s} {'vs mesh':>8s} {'p90':>6s}")
    for radius in radii:
        block = summary[str(radius)]
        print(f"{radius:7.2f} {block['median_support']:8.0f} {block['median_diagonal_m']:8.3f} "
              f"{block['median_ratio_to_mesh']:8.2f} {block['p90_ratio_to_mesh']:6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
