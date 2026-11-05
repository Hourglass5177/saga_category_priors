"""Score carved blobs by cross-view 2-D mask agreement.

A carved blob is only worth keeping as an instance if the photographs agree that
it is an object: it should land inside a segmentation mask in many of the frames
that actually see it. The pipeline already uses this idea (``semantic_voting``),
but only for instances that survived clustering; it has never been applied to the
fragments carved out of a large host.

The projection follows COLMAP's convention ``x_cam = R(q) @ X + t`` and lands in
the same camera-space pixel grid the masks are stored in (the pipeline's writer
undoes its own 90-degree rotation with ``permute(0, 2, 1).flip(1)``). Visibility
is approximated with a coarse z-buffer built from the whole scene, so a blob hidden
behind a wall does not collect votes from frames that cannot see it.

    python tools/mask_vote_score.py --scene scene0389_00 --frames 15
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_cameras(path: Path) -> dict:
    cameras = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        cameras[int(fields[0])] = {"model": fields[1], "w": int(fields[2]), "h": int(fields[3]),
                                   "params": [float(value) for value in fields[4:]]}
    return cameras


def read_images(path: Path) -> dict:
    images = {}
    lines = [line.rstrip("\n") for line in path.read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")]
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        fields = line.split()
        images[int(fields[0])] = {
            "q": np.asarray([float(value) for value in fields[1:5]]),
            "t": np.asarray([float(value) for value in fields[5:8]]),
            "camera": int(fields[8]),
            "name": " ".join(fields[9:]),
        }
        index += 2  # every image line is followed by a keypoint line
    return images


def qvec_to_rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])


def intrinsics(camera: dict) -> tuple[float, float, float, float]:
    params = camera["params"]
    if camera["model"] == "PINHOLE":
        return params[0], params[1], params[2], params[3]
    if camera["model"] == "SIMPLE_PINHOLE":
        return params[0], params[0], params[1], params[2]
    raise ValueError(f"unsupported camera model {camera['model']}")


def project(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray,
            camera: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera_xyz = points @ rotation.T + translation
    depth = camera_xyz[:, 2]
    fx, fy, cx, cy = intrinsics(camera)
    safe = np.where(np.abs(depth) > 1e-6, depth, 1e-6)
    u = fx * camera_xyz[:, 0] / safe + cx
    v = fy * camera_xyz[:, 1] / safe + cy
    return u, v, depth


def block_max(mask: np.ndarray, factor: int) -> np.ndarray:
    height = mask.shape[0] // factor * factor
    width = mask.shape[1] // factor * factor
    trimmed = mask[:height, :width]
    return trimmed.reshape(height // factor, factor, width // factor, factor).any(axis=(1, 3))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--predictions", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/full/a0"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--frames", type=int, default=15, help="how many mask frames to sample")
    parser.add_argument("--factor", type=int, default=4, help="coarse grid factor")
    parser.add_argument("--min-visible", type=int, default=8, help="visible coarse cells to count a frame")
    parser.add_argument("--coverage", type=float, default=0.5)
    parser.add_argument("--max-mask-area", type=float, default=0.25, help="masks larger than this fraction of the frame cannot vote")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import torch

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz
    from tools.scale_adaptive_cluster import read_ply_columns

    root = args.saga_root / args.scene
    sparse = root / "fastRecon/dense/sparse/0"
    cameras = read_cameras(sparse / "cameras.txt")
    images = read_images(sparse / "images.txt")
    xyz = read_ply_columns(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply",
                           ["x", "y", "z"])
    labels = np.asarray(json.loads((args.predictions / args.scene / "output.json").read_text())["point_labels"])

    mask_dir = root / "saga/masks"
    available = sorted(mask_dir.glob("frame-*.pt"))
    if not available:
        raise SystemExit(f"no masks under {mask_dir}")
    stride = max(1, len(available) // args.frames)
    chosen = available[::stride][: args.frames]

    name_to_image = {image["name"].split(".")[0]: image for image in images.values()}
    factor = args.factor
    buffers = []
    for path in chosen:
        image = name_to_image.get(path.stem)
        if image is None:
            continue
        camera = cameras[image["camera"]]
        rotation = qvec_to_rotation(image["q"])
        u, v, depth = project(xyz, rotation, image["t"], camera)
        front = depth > 0.1
        height = camera["h"] // factor
        width = camera["w"] // factor
        cu = np.floor(u / factor).astype(np.int64)
        cv = np.floor(v / factor).astype(np.int64)
        inside = front & (cu >= 0) & (cu < width) & (cv >= 0) & (cv < height)
        zbuffer = np.full((height, width), np.inf)
        np.minimum.at(zbuffer, (cv[inside], cu[inside]), depth[inside])
        masks = torch.load(path, map_location="cpu")
        masks = np.asarray(masks, dtype=bool)
        if masks.shape[-2:] != (camera["h"], camera["w"]):
            masks = masks.transpose(0, 2, 1)[:, ::-1] if masks.shape[-2:] == (camera["w"], camera["h"]) else masks
        coarse = np.stack([block_max(mask, factor) for mask in masks]) if len(masks) else np.zeros((0, height, width), bool)
        buffers.append({"image": image, "camera": camera, "rotation": rotation,
                        "zbuffer": zbuffer, "masks": coarse,
                        "factor": factor, "height": height, "width": width})
    print(f"{args.scene}: {len(buffers)} frames with masks")

    # carve the same blobs the clustering experiment produced
    sizes = {int(i): int((labels == i).sum()) for i in set(labels.tolist()) if i >= 0}
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def components(points: np.ndarray, index: np.ndarray, voxel: float = 0.03, min_size: int = 30):
        if len(index) < min_size:
            return []
        cells = np.floor(points[index] / voxel).astype(np.int64)
        unique, inverse = np.unique(cells, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        lut = {tuple(cell): position for position, cell in enumerate(unique)}
        rows, cols = [], []
        for position, cell in enumerate(unique):
            for axis in range(3):
                neighbour = list(cell)
                neighbour[axis] += 1
                other = lut.get(tuple(neighbour))
                if other is not None:
                    rows.append(position)
                    cols.append(other)
        graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(unique), len(unique)))
        _, comp = connected_components(graph, directed=False)
        return [index[comp[inverse] == value] for value in range(comp.max() + 1)
                if (comp[inverse] == value).sum() >= min_size]

    blobs = []
    for host, size in sizes.items():
        if size < 5000:
            continue
        members = np.flatnonzero(labels == host)
        points = xyz[members]
        if float(np.linalg.norm(points.max(0) - points.min(0))) < 1.0:
            continue
        centroid = points.mean(0)
        _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
        residual = np.abs((points - centroid) @ vt[2])
        for comp in components(xyz, members[residual > 0.04]):
            extent = float(np.linalg.norm(xyz[comp].max(0) - xyz[comp].min(0)))
            if extent > 1.0:
                continue
            blobs.append({"host": host, "members": comp, "extent": round(extent, 3)})

    for blob in blobs:
        points = xyz[blob["members"]]
        scores, details = [], []
        for buffer in buffers:
            camera = buffer["camera"]
            u, v, depth = project(points, buffer["rotation"], buffer["image"]["t"], camera)
            cu = np.floor(u / buffer["factor"]).astype(np.int64)
            cv = np.floor(v / buffer["factor"]).astype(np.int64)
            inside = (depth > 0.1) & (cu >= 0) & (cu < buffer["width"]) & (cv >= 0) & (cv < buffer["height"])
            if inside.sum() < 1:
                continue
            visible = inside & (depth <= buffer["zbuffer"][cv.clip(0, buffer["height"] - 1),
                                                         cu.clip(0, buffer["width"] - 1)] + 0.15)
            if visible.sum() < args.min_visible:
                continue
            cells = np.unique(np.stack([cv[visible], cu[visible]], axis=1), axis=0)
            if not len(buffer["masks"]):
                continue
            best = 0.0
            best_area = 1.0
            for mask in buffer["masks"]:
                area = float(mask.mean())
                # A floor mask covers most of the frame and would "explain" any
                # blob by chance; only object-sized masks may cast a vote.
                if area > args.max_mask_area:
                    continue
                covered = float(mask[cells[:, 0], cells[:, 1]].mean())
                if covered > best:
                    best, best_area = covered, area
            if best_area > args.max_mask_area:
                continue
            scores.append(1.0 if best >= args.coverage else 0.0)
            details.append([round(best, 2), round(best_area, 3)])
        blob["vote"] = float(np.mean(scores)) if scores else 0.0
        blob["frames_seen"] = len(scores)
        blob["coverage"] = details

    # label each blob against GT for evaluation only
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.zeros(len(xyz), dtype=np.int64)
    truth[mapped] = ground.instance[nearest[mapped]]
    support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)
    for blob in blobs:
        best_iou, best_id = 0.0, -1
        values, counts = np.unique(truth[blob["members"]], return_counts=True)
        for value, count in zip(values, counts):
            if value <= 0:
                continue
            iou = count / (len(blob["members"]) + int(support[value]) - count)
            if iou > best_iou:
                best_iou, best_id = float(iou), int(value)
        blob["iou"] = round(best_iou, 3)
        blob["gt"] = best_id
        blob["gt_support"] = int(support[best_id]) if best_id > 0 else 0
        blob.pop("members", None)

    payload = {"scene": args.scene, "frames": len(buffers), "blobs": blobs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    good = [b for b in blobs if b["iou"] >= 0.25]
    print(json.dumps({"blobs": len(blobs), "good": len(good),
                      "vote_good_mean": round(float(np.mean([b["vote"] for b in good])), 3) if good else 0.0,
                      "vote_bad_mean": round(float(np.mean([b["vote"] for b in blobs if b["iou"] < 0.25])), 3)
                      if len(good) < len(blobs) else 0.0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
