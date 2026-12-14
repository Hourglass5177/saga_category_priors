"""Ground-truth visible masks and seed points of the small objects (object-first ceiling; CPU).

For one scene: the small GT objects (SAGA20, >= 100 vertices, PCA-OBB diagonal <= 0.886 m;
``tools/recon_small_probe.small_objects``) are numbered 0..K-1. For every training view
(cameras of the half-resolution scene root, 960 x 720) all GT vertices (~0.5 cm apart) are
projected with the camera's ``full_proj_transform`` (same pixel convention as
``category_priors.focus_densify.project_in_mask``), splatted as 3 x 3 pixel blocks into a
depth buffer, and each pixel takes the object index of its front-most vertex (-1 = not a
small object). Each object's mask is closed once (3 x 3) and its holes filled (flat objects
on walls z-fight with the wall vertices behind them).

Output ``<output>/<scene>.npz``:
    ``<image name>``  int16 index map (H x W), only frames with an object of >= 20 pixels
    ``seed_xyz`` / ``seed_id``  up to ``--seeds`` GT vertices per object
    ``objects``  JSON string: index -> GT instance, class, small flag, vertex count
    (``--include-large`` numbers the non-small SAGA20 objects too, after the small ones)

    python tools/make_gt_object_masks.py --gt <gt_saga20> --saga-root <spp-t1h/saga_root> \
        --scene 618310ed87 --sh-degree 3 --output <objfirst/masks>
"""
from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def index_map(coords, owner, view, proj, width, height):
    """Front-most small-object index per pixel (-1 elsewhere) by splatted depth buffer."""
    ones = np.ones((len(coords), 1))
    homo = np.hstack([coords, ones])
    depth = (homo @ view)[:, 2]
    clip = homo @ proj
    w = clip[:, 3]
    front = (w > 1e-6) & (depth > 0.05)
    px = ((clip[front, 0] / w[front] + 1.0) * width - 1.0) * 0.5
    py = ((clip[front, 1] / w[front] + 1.0) * height - 1.0) * 0.5
    col0, row0 = np.round(px).astype(np.int64), np.round(py).astype(np.int64)
    z0, own0 = depth[front], owner[front]
    zbuf = np.full(height * width, np.inf)
    label = np.full(height * width, -1, dtype=np.int64)
    for dy, dx in OFFSETS:
        row, col = row0 + dy, col0 + dx
        ok = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        flat, z, own = row[ok] * width + col[ok], z0[ok], own0[ok]
        order = np.lexsort((z, flat))            # by pixel, nearest first
        flat, z, own = flat[order], z[order], own[order]
        first = np.ones(len(flat), dtype=bool)
        first[1:] = flat[1:] != flat[:-1]
        flat, z, own = flat[first], z[first], own[first]
        closer = z < zbuf[flat]
        zbuf[flat[closer]] = z[closer]
        label[flat[closer]] = own[closer]
    return label.reshape(height, width)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--min-pixels", type=int, default=20)
    parser.add_argument("--min-vertices", type=int, default=100)
    parser.add_argument("--include-large", action="store_true",
                        help="also number the non-small SAGA20 objects (after the small ones, "
                             "so small indices are unchanged); small objects win shared pixels")
    args = parser.parse_args()

    from scipy.ndimage import binary_closing, binary_fill_holes

    from arguments import ModelParams, PipelineParams
    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.evaluator import load_ground_truth_npz
    from category_priors.taxonomy import load_taxonomy
    from postprocess import _load_cameras
    from tools.recon_small_probe import small_objects

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    small_diag = load_evaluation_strata().small_diagonal_threshold_m
    coords, gt = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    objects = small_objects(coords, gt, saga20, args.min_vertices, small_diag,
                            include_large=args.include_large)
    owner = np.full(len(coords), -1, dtype=np.int64)
    rng = np.random.default_rng(0)
    seed_xyz, seed_id, table = [], [], []
    for k, obj in enumerate(objects):
        vertices = np.flatnonzero(obj["vertices"])
        owner[vertices] = k
        pick = rng.choice(vertices, size=min(args.seeds, len(vertices)), replace=False)
        seed_xyz.append(coords[pick])
        seed_id.append(np.full(len(pick), k, dtype=np.int64))
        table.append({"index": k, "gt_instance": obj["gt_instance"], "class": obj["class"],
                      "small": obj["small"],
                      "vertices": int(len(vertices))})

    base = args.saga_root / args.scene
    parser = ArgumentParser()
    ModelParams(parser), PipelineParams(parser)
    run_args = parser.parse_args([
        "--sh_degree", str(args.sh_degree),
        "--images_path", str(base / "fastRecon/dense/sparse/0/images"),
        "--sparse_path", str(base / "fastRecon/dense/sparse/0"),
        "--point_cloud_path", str(base / PLY),
    ])
    maps, visible = {}, np.zeros(len(objects), dtype=np.int64)
    for camera in _load_cameras(run_args):
        view = camera.world_view_transform.detach().cpu().double().numpy()
        proj = camera.full_proj_transform.detach().cpu().double().numpy()
        label = index_map(coords, owner, view, proj, camera.image_width, camera.image_height)
        out = np.full(label.shape, -1, dtype=np.int16)
        for k in np.unique(label[label >= 0]):
            mask = binary_fill_holes(binary_closing(label == k, structure=np.ones((3, 3), bool)))
            if int(mask.sum()) >= args.min_pixels:
                out[mask & (out < 0)] = k
                visible[k] += 1
        if (out >= 0).any():
            maps[camera.image_name] = out
        print(f"{camera.image_name}: {len(np.unique(out[out >= 0]))} objects", flush=True)
    for k, row in enumerate(table):
        row["views"] = int(visible[k])
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / f"{args.scene}.npz", **maps,
                        seed_xyz=np.concatenate(seed_xyz).astype(np.float32),
                        seed_id=np.concatenate(seed_id),
                        objects=np.asarray(json.dumps(table)))
    print(json.dumps({"scene": args.scene, "objects": len(table), "frames": len(maps),
                      "never_in_view": int((visible == 0).sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
