"""Score a prediction against a ScanNet++ GT built by ``tools/scannetpp_gt.py``.

The ScanNet evaluator cannot be reused as-is: ScanNet++ has its own class vocabulary
and its own annotation order, so the instance id alone says nothing about the class.
``scannetpp_gt.py`` now stores the per-instance class names, and this tool joins the
two and reports the same quantities the tail study needs -- hit, absorbed, missed.

Gaussians are mapped onto mesh vertices with a nearest-neighbour query, the same rule
the ScanNet evaluation uses; the laser mesh is the geometry the annotation lives on.

    python tools/scannetpp_eval.py --gt outputs/scannetpp/gt_raw \
        --predictions outputs/scannetpp/a0 --scene 8e6ff28354 \
        --saga-root outputs/scannetpp/prepared_small/scenes --output eval.json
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

TARGET_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")


def load_ply_xyz(path: Path) -> np.ndarray:
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"]
    return np.stack([np.asarray(vertex[axis], dtype=np.float64) for axis in ("x", "y", "z")], axis=1)


def map_gaussians_to_vertices(xyz: np.ndarray, coords: np.ndarray, radius: float):
    """Nearest vertex for every Gaussian, with ``-1`` where nothing is close enough."""
    from scipy.spatial import cKDTree

    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=radius, workers=-1)
    mapped = np.isfinite(distance)
    index = np.where(mapped, nearest, -1)
    return index, mapped


def summarise(truth: np.ndarray, labels: np.ndarray, valid: np.ndarray,
              instance_classes: list[str], target_classes: tuple[str, ...],
              support_threshold: int, iou_threshold: float,
              absorbed_fraction: float) -> dict:
    """Per-class hit/absorbed/missed over the target classes.

    ``truth`` is the GT instance id of every Gaussian (``0`` background), ``labels`` the
    predicted instance id and ``valid`` whether the Gaussian actually reached the mesh.
    An instance counts as *absorbed* when one prediction covers most of it without
    reaching the IoU bar -- that is the failure the tail study is trying to repair.
    """
    predictions = [int(value) for value in np.unique(labels) if value >= 0]
    support = np.bincount(truth[truth > 0], minlength=len(instance_classes))
    truth_size = support.copy()
    rows = {name: {"gt": 0, "small": 0, "hit": 0, "small_hit": 0, "absorbed": 0,
                   "small_absorbed": 0, "missed": 0, "small_missed": 0,
                   "unrepresented": 0, "supported": 0}
            for name in target_classes}
    for instance_id in range(1, len(instance_classes)):
        name = instance_classes[instance_id]
        if name not in rows or instance_id >= len(truth_size):
            continue
        members = truth == instance_id
        size = int(truth_size[instance_id])
        small = size < support_threshold
        row = rows[name]
        # A GT instance the reconstruction never reaches is still a GT instance: it
        # stays in the denominator and is reported as unrepresented, so "the mesh has
        # no Gaussians here" is never confused with "the segmenter cut it wrong".
        if not members.any() or not valid[members].any():
            row["gt"] += 1
            row["small"] += int(small)
            row["unrepresented"] += 1
            row["small_unrepresented"] = row.get("small_unrepresented", 0) + int(small)
            continue
        row["gt"] += 1
        row["small"] += int(small)
        row["supported"] += 1
        best_iou = 0.0
        best_cover = 0.0
        for prediction in predictions:
            predicted = labels == prediction
            overlap = int(np.count_nonzero(predicted & members))
            if not overlap:
                continue
            iou = overlap / float(np.count_nonzero(predicted | members))
            best_iou = max(best_iou, iou)
            best_cover = max(best_cover, overlap / max(size, 1))
        if best_iou >= iou_threshold:
            row["hit"] += 1
            row["small_hit"] += int(small)
        elif best_cover >= absorbed_fraction:
            row["absorbed"] += 1
            row["small_absorbed"] += int(small)
        else:
            row["missed"] += 1
            row["small_missed"] += int(small)
    total = {key: 0 for key in ("gt", "small", "hit", "small_hit", "absorbed",
                                "small_absorbed", "missed", "small_missed",
                                "unrepresented", "supported", "small_unrepresented")}
    for row in rows.values():
        for key in total:
            total[key] += row.get(key, 0)
    return {"per_class": rows, "total": total}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--saga-root", type=Path, required=True,
                        help="directory holding <scene>/output_models/... and saga/")
    parser.add_argument("--classes", nargs="+", default=list(TARGET_CLASSES))
    parser.add_argument("--support", type=int, default=1500)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--absorbed-fraction", type=float, default=0.5)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ground_truth = np.load(args.gt / f"{args.scene}.npz")
    summary = json.loads((args.gt / f"{args.scene}.json").read_text(encoding="utf-8"))
    instance_classes = summary.get("instance_classes")
    if not instance_classes:
        raise SystemExit("the GT summary has no instance_classes; rebuild it with the current tool")

    root = args.saga_root / args.scene
    xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    prediction = json.loads((args.predictions / args.scene / "output.json").read_text(encoding="utf-8"))
    labels = np.asarray(prediction["point_labels"], dtype=np.int64)
    if len(labels) != len(xyz):
        raise SystemExit(f"prediction has {len(labels)} labels for {len(xyz)} Gaussians")

    index, mapped = map_gaussians_to_vertices(xyz, ground_truth["coords"], args.radius)
    truth = np.zeros(len(xyz), dtype=np.int64)
    truth[mapped] = ground_truth["instance"][index[mapped]]
    result = summarise(truth, labels, mapped, instance_classes, tuple(args.classes),
                       args.support, args.iou, args.absorbed_fraction)
    total_predictions = int(np.count_nonzero(np.unique(labels) >= 0))
    result["scene"] = args.scene
    result["mapped_fraction"] = round(float(mapped.mean()), 4)
    result["predictions"] = total_predictions
    result["support"] = int(np.count_nonzero(truth > 0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"mapped {result['mapped_fraction']:.1%} of Gaussians onto the mesh, "
          f"{total_predictions} predicted instances")
    print("hit rates are reported twice: over every GT instance (unrepresented ones "
          "count as failures) and over the instances the reconstruction actually reaches")
    header = (f"{'class':10s} {'gt':>4s} {'hit':>4s} {'absorbed':>8s} {'missed':>6s} "
              f"{'unrepr':>6s} {'hit/sup':>8s}")
    print(header)
    for name, row in result["per_class"].items():
        if row["gt"]:
            rate = row["hit"] / max(row.get("supported", 0), 1)
            print(f"{name:10s} {row['gt']:4d} {row['hit']:4d} {row['absorbed']:8d} "
                  f"{row['missed']:6d} {row.get('unrepresented', 0):6d} {rate:8.1%}")
    total = result["total"]
    rate = total["hit"] / max(total.get("supported", 0), 1)
    print(f"{'total':10s} {total['gt']:4d} {total['hit']:4d} {total['absorbed']:8d} "
          f"{total['missed']:6d} {total.get('unrepresented', 0):6d} {rate:8.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
