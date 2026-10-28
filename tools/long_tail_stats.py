"""Per-instance Gaussian support for ScanNet200 ground truth. CPU only.

Answers one question: how many Gaussians does each labelled object actually
have? That number decides whether the teacher pipeline can ever see it -- the
global branch samples 10,000 points from the whole scene and needs
``min_cluster_size=10`` of them, so an object needs roughly ``N/1000`` Gaussians
before it can form a cluster at all.

    python tools/long_tail_stats.py --scenes configs/baseline/phase1-scenes.json \
        --saga-root /mnt/data/.../data/scannet-saga \
        --scannet-minimal /mnt/data/.../data/scannet-minimal \
        --label-map  /mnt/data/.../data/scannet-minimal/scannetv2-labels.combined.tsv \
        --output /mnt/data/.../outputs/long-tail-stats

Ground truth never feeds the prediction; this is an offline measurement over
the same mesh domain the official evaluator uses.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_segments(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(payload["segIndices"], dtype=np.int64)


def read_groups(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["segGroups"]


def vertex_instances(groups: list[dict], segments: np.ndarray) -> tuple[np.ndarray, dict[int, dict]]:
    """ScanNet stores objectId + 1 as the vertex instance value."""
    labels = np.zeros(len(segments), dtype=np.int64)
    meta = {}
    for group in groups:
        instance = int(group["objectId"]) + 1
        mask = np.isin(segments, group["segments"])
        labels[mask] = instance
        meta[instance] = {"raw_label": group.get("label", ""),
                          "vertices": int(mask.sum())}
    return labels, meta


def read_ply_xyz(path: Path) -> np.ndarray:
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"]
    return np.column_stack([np.asarray(vertex[name], dtype=np.float64)
                            for name in ("x", "y", "z")])


def gt_frame_transform(scene_root: Path) -> np.ndarray:
    """Mesh -> Gaussian frame, taken from the reconstruction's own manifest.

    The reconstructions were built with ScanNet ``axisAlignment`` applied to the
    cameras and mesh; the raw ``scannet-minimal`` mesh is still in the original
    frame. Without this the two clouds sit metres apart and almost nothing maps.
    """
    manifest = json.loads((scene_root / "scene_preparation_manifest.json").read_text(encoding="utf-8"))
    alignment = np.asarray(manifest["axis_alignment"], dtype=np.float64)
    transform = np.asarray(manifest.get("gaussian_to_gt_transform",
                                       np.eye(4).tolist()), dtype=np.float64)
    if alignment.shape != (4, 4) or transform.shape != (4, 4):
        raise ValueError(f"{scene_root}: expected 4x4 transforms")
    return transform @ alignment


def apply_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate((points, np.ones((len(points), 1))), axis=1)
    result = homogeneous @ matrix.T
    return result[:, :3] / result[:, 3:4]


def load_label_map(path: Path) -> dict[str, str]:
    """Raw NYU label -> canonical ScanNet200 class name."""
    table = {}
    with path.open(encoding="utf-8") as handle:
        header = handle.readline()
        if "raw_category" not in header:
            raise ValueError(f"unexpected label map header: {header!r}")
        columns = header.rstrip("\n").split("\t")
        cat = columns.index("raw_category")
        name = columns.index("category")
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) <= max(cat, name):
                continue
            table.setdefault(fields[cat], fields[name].lower())
    return table


def scene_rows(scene: str, saga_root: Path, minimal: Path, label_map: dict[str, str],
               radius: float) -> tuple[list[dict], dict]:
    from scipy.spatial import cKDTree

    scan = minimal / "scans" / scene
    groups = read_groups(scan / f"{scene}.aggregation.json")
    segments = read_segments(scan / f"{scene}_vh_clean_2.0.010000.segs.json")
    labels, meta = vertex_instances(groups, segments)
    coords = read_ply_xyz(scan / f"{scene}_vh_clean_2.ply")
    if len(coords) != len(labels):
        raise ValueError(f"{scene}: mesh vertices and segmentation disagree")
    coords = apply_transform(coords, gt_frame_transform(saga_root / scene))
    ply = saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    gaussians = read_ply_xyz(ply)

    tree = cKDTree(coords)
    distances, nearest = tree.query(gaussians, k=1, distance_upper_bound=radius, workers=-1)
    mapped = np.isfinite(distances)
    assigned = labels[nearest[mapped]]

    counts = np.zeros(labels.max() + 1, dtype=np.int64)
    values, freq = np.unique(assigned, return_counts=True)
    counts[values] = freq
    for instance, row in meta.items():
        points = coords[labels == instance]
        row["bbox_diag_m"] = float(np.linalg.norm(points.max(0) - points.min(0))) if len(points) else 0.0
    diagnostics = {"scene": scene, "gaussians": int(len(gaussians)),
                   "mapped_fraction": float(mapped.mean()),
                   "median_nn_m": float(np.median(distances[mapped])) if mapped.any() else None,
                   "global_branch_floor": int(len(gaussians) / 1000)}
    rows = []
    for instance, row in sorted(meta.items()):
        if instance <= 0:
            continue
        rows.append(dict(scene=scene, instance=instance,
                         raw_label=row["raw_label"],
                         category=label_map.get(row["raw_label"], row["raw_label"]).strip(),
                         gaussians=int(counts[instance]),
                         gt_vertices=row["vertices"],
                         bbox_diag_m=round(row["bbox_diag_m"], 4)))
    return rows, diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scannet-minimal", type=Path, required=True)
    parser.add_argument("--label-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=0.05)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)
    table = load_label_map(args.label_map)
    all_rows, diagnostics = [], []
    for index, scene in enumerate(scenes, 1):
        try:
            rows, diag = scene_rows(scene, args.saga_root, args.scannet_minimal, table, args.radius)
        except FileNotFoundError as error:
            diagnostics.append({"scene": scene, "error": str(error)})
            continue
        all_rows.extend(rows)
        diagnostics.append(diag)
        print(f"[{index}/{len(scenes)}] {scene}: {len(rows)} instances, "
              f"floor={diag['global_branch_floor']}, nn={diag['median_nn_m']}", flush=True)

    csv_path = args.output / "instances.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]) if all_rows else ["scene"])
        writer.writeheader()
        writer.writerows(all_rows)

    counts = np.asarray([row["gaussians"] for row in all_rows], dtype=np.int64)
    report = {
        "scenes": len(scenes),
        "instances": len(all_rows),
        "radius_m": args.radius,
        "gaussian_quantiles": {q: int(np.quantile(counts, float(q))) for q in
                               ("0.05", "0.25", "0.5", "0.75", "0.95")} if len(counts) else {},
        "diagnostics": diagnostics,
    }
    # per-scene comparison against its own sampling floor
    by_scene = {}
    for row in all_rows:
        by_scene.setdefault(row["scene"], []).append(row["gaussians"])
    floors_by_scene = {d["scene"]: d.get("global_branch_floor") for d in diagnostics if "scene" in d}
    below = [g < floors_by_scene[s] for s, values in by_scene.items()
             for g in values if floors_by_scene.get(s)]
    report["below_global_floor_fraction"] = float(np.mean(below)) if below else None
    report["instances_below_floor"] = int(np.sum(below)) if below else 0
    (args.output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("instances", "gaussian_quantiles", "below_global_floor_fraction")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
