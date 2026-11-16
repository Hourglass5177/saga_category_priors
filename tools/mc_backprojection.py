"""Project per-frame masks onto Gaussians for the MaskClustering graph core.

The upstream MaskClustering code backprojects RGB-D pixels with Open3D/PyTorch3D
and ball-queries the scene point cloud.  Our scenes already have the 3DGS
Gaussians and COLMAP cameras, so we replace only that data adapter: project every
Gaussian, keep the z-buffer winners, and assign each visible Gaussian to the mask
that covers its pixel.  No graph logic lives here.

This adapter is deliberately mask-source agnostic: pass `--masks` pointing either
at the teacher's Grounded-SAM masks (`<scene>/saga/masks`) or at AMG masks
(`$W/amg_masks/<scene>`).  AMG masks overlap heavily; `--priority small` resolves
overlaps in favour of the smallest mask, which preserves small objects.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class MaskSequence:
    def __init__(self, scene: str, saga_root: Path, masks_dir: Path,
                 factor: int = 1, min_support: int = 40,
                 max_mask_area: float = 0.25, priority: str = "small",
                 max_frames: int = 0, depth_tolerance: float = 0.15,
                 overlap_limit: float = 0.0):
        import torch

        from category_priors.evaluator import load_ply_xyz
        from tools.mask_vote_score import read_cameras, read_images

        self.scene = scene
        self.saga_root = Path(saga_root)
        self.masks_dir = Path(masks_dir)
        self.factor = int(factor)
        self.min_support = int(min_support)
        self.max_mask_area = float(max_mask_area)
        self.priority = priority
        self.depth_tolerance = float(depth_tolerance)
        self.overlap_limit = float(overlap_limit)
        root = self.saga_root / scene
        sparse = root / "fastRecon/dense/sparse/0"
        self.cameras = read_cameras(sparse / "cameras.txt")
        self.images = read_images(sparse / "images.txt")
        self.by_name = {image["name"].split(".")[0]: image
                        for image in self.images.values()}
        self.xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/"
                                      "scene_point_cloud.ply")
        paths = sorted(self.masks_dir.glob("frame-*.png"))
        if not paths:
            paths = sorted(self.masks_dir.glob("frame-*.pt"))
        if max_frames:
            stride = max(1, len(paths) // max_frames)
            paths = paths[::stride][:max_frames]
        self.mask_paths = {path.stem: path for path in paths if path.stem in self.by_name}
        self.frame_list = sorted(self.mask_paths)
        if not self.frame_list:
            raise SystemExit(f"no mask/camera pairs under {self.masks_dir}")

    def get_scene_points(self) -> np.ndarray:
        return self.xyz

    def _mask_image(self, path: Path) -> tuple[np.ndarray, np.ndarray, list[int]]:
        if path.suffix.lower() == ".png":
            import cv2
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise SystemExit(f"cannot read {path}")
            if image.ndim == 3:
                # CropFormer writes a label PNG in our setup; if a colour image is
                # supplied, use its first channel as the label (documented upstream).
                image = image[..., 0]
            ids = [int(value) for value in np.unique(image) if int(value) != 0]
            masks = np.stack([image == value for value in ids], axis=0) if ids else np.zeros((0, *image.shape), bool)
            areas = masks.reshape(len(masks), -1).mean(axis=1) if len(masks) else np.zeros(0)
            keep = areas <= self.max_mask_area
            return masks[keep], areas[keep], [value for value, flag in zip(ids, keep) if flag]
        import torch
        masks = np.asarray(torch.load(path, map_location="cpu"), dtype=bool)
        if masks.ndim == 2:
            masks = masks[None]
        areas = masks.reshape(len(masks), -1).mean(axis=1)
        keep = areas <= self.max_mask_area
        return masks[keep], areas[keep], [index + 1 for index in np.flatnonzero(keep)]

    def mask_info(self, frame_id: str) -> tuple[dict[int, set[int]], list[int]]:
        from tools.mask_vote_score import block_max, project, qvec_to_rotation

        image = self.by_name[frame_id]
        camera = self.cameras[image["camera"]]
        rotation = qvec_to_rotation(image["q"])
        u, v, depth = project(self.xyz, rotation, image["t"], camera)
        factor = self.factor
        height, width = camera["h"] // factor, camera["w"] // factor
        cu = np.floor(u / factor).astype(np.int64)
        cv = np.floor(v / factor).astype(np.int64)
        inside = ((depth > 0.1) & (cu >= 0) & (cu < width)
                  & (cv >= 0) & (cv < height))
        zbuffer = np.full((height, width), np.inf)
        np.minimum.at(zbuffer, (cv[inside], cu[inside]), depth[inside])
        visible = inside & (depth <= zbuffer[cv.clip(0, height - 1),
                                              cu.clip(0, width - 1)] + self.depth_tolerance)
        index = np.flatnonzero(visible)
        if not len(index):
            return {}, []
        cells = np.stack([cv[index], cu[index]], axis=1)
        masks, areas, mask_ids = self._mask_image(self.mask_paths[frame_id])
        if not len(masks):
            return {}, []
        scores_path = self.mask_paths[frame_id].with_suffix(".scores.npy")
        scores = None
        if scores_path.is_file():
            try:
                scores = np.load(scores_path).reshape(-1)
                if len(scores) != len(masks):
                    scores = None
            except Exception:
                scores = None
        if self.priority == "score" and scores is not None:
            order = np.argsort(-scores)  # highest priority first
        elif self.priority == "large":
            order = np.argsort(-areas)
        else:
            order = np.argsort(areas)  # smallest objects first
        labels = np.zeros((height, width), dtype=np.uint16)
        occupied = np.zeros((height, width), dtype=bool)
        selected: list[int] = []
        selected_ids: dict[int, int] = {}
        for position in order:
            mask = masks[position]
            if factor > 1:
                mask = block_max(mask, factor)
                if mask.shape != (height, width):
                    continue
            area = int(mask.sum())
            if area == 0:
                continue
            if self.overlap_limit < 1.0:
                overlap = int((mask & occupied).sum()) / area
                if overlap > self.overlap_limit:
                    continue
            mask_id = int(mask_ids[position])
            selected.append(int(position))
            selected_ids[int(position)] = mask_id
            labels[mask] = mask_id
            occupied |= mask
        mask_info: dict[int, set[int]] = {}
        frame_points: set[int] = set()
        for position in selected:
            mask_id = selected_ids[int(position)]
            members = index[labels[cells[:, 0], cells[:, 1]] == mask_id]
            if len(members) < self.min_support:
                continue
            mask_info[mask_id] = set(int(value) for value in members)
            frame_points.update(mask_info[mask_id])
        return mask_info, sorted(frame_points)


def frame_backprojection(dataset: MaskSequence, scene_points, frame_id: str):
    """Drop-in replacement for the upstream `frame_backprojection`."""
    del scene_points  # the adapter already holds the Gaussian centres
    return dataset.mask_info(frame_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--max-mask-area", type=float, default=0.25)
    parser.add_argument("--priority", choices=("small", "large", "score"), default="small")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--overlap-limit", type=float, default=0.0,
                        help="0 = classic overwrite; 0.2 = keep masks with <=20%% overlap")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = MaskSequence(args.scene, args.saga_root, args.masks, args.factor,
                           args.min_support, args.max_mask_area, args.priority,
                           args.max_frames, 0.15, args.overlap_limit)
    rows = []
    for frame_id in dataset.frame_list:
        info, points = dataset.mask_info(frame_id)
        rows.append({"frame": frame_id, "masks": len(info), "points": len(points)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(__import__("json").dumps(
        {"scene": args.scene, "frames": len(rows), "rows": rows}, ensure_ascii=False),
        encoding="utf-8")
    print({"scene": args.scene, "frames": len(rows),
           "masks": sum(row["masks"] for row in rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
