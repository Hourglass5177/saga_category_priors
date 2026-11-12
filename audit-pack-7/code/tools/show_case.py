"""Show one ground-truth object and what each arm predicted on it, as pictures.

For a named class in a named scene: render the GT instance mask from its best view, crop the
original photograph with that mask, save the crop, and report which predicted instance (if
any) in each arm covers it.

    python tools/show_case.py --scene scene0351_01 --class phone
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
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--class", dest="wanted", required=True)
    parser.add_argument("--arms", nargs="+", required=True,
                        help="name=directory pairs")
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--out", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/cases"))
    args = parser.parse_args()

    import torch
    from PIL import Image
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from gaussian_renderer import render
    from postprocess import _load_cameras
    from scene import GaussianModel
    from tools.clip_name import crop_box, read_photo
    from tools.render_instances import build_args
    from tools.target_eval import _vertex_instance_classes

    root = args.xyz_root / args.scene
    xyz = load_ply_xyz(root / POINT_CLOUD)
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    names = _vertex_instance_classes(ground.semantic, ground.instance,
                                     load_taxonomy().canonical_classes)
    target = [value for value, name in names.items() if name == args.wanted]
    if not target:
        print(json.dumps({"error": f"no {args.wanted} in {args.scene}"}))
        return 0
    instance = int(target[0])
    members = np.flatnonzero(truth == instance)

    runtime = build_args(root)
    gaussians = GaussianModel(runtime.sh_degree)
    gaussians.load_ply(runtime.point_cloud_path)
    cameras = _load_cameras(runtime)
    colours = np.zeros((len(xyz), 3), dtype=np.float32)
    colours[members] = 1.0
    override = torch.from_numpy(colours).cuda()
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    best = None
    with torch.no_grad():
        for camera in cameras:
            image = render(camera, gaussians, runtime, background, override_color=override)["render"]
            mask = image[0].detach().cpu().numpy() > 0.6
            pixels = int(mask.sum())
            if best is None or pixels > best[0]:
                best = (pixels, camera, mask)
    pixels, camera, mask = best
    photo = read_photo(root / "fastRecon/dense/sparse/0/images", camera.image_name)
    top, left, bottom, right = crop_box(mask, 0.35, 128)
    args.out.mkdir(parents=True, exist_ok=True)
    crop = photo[top:bottom, left:right]
    Image.fromarray(crop).resize((crop.shape[1] * 2, crop.shape[0] * 2), Image.BICUBIC).save(
        args.out / f"{args.scene}_{args.wanted}_gt.png")
    # a wider context crop, so the surroundings are visible too
    pad = int(1.2 * max(bottom - top, right - left))
    wide = photo[max(0, top - pad):bottom + pad, max(0, left - pad):right + pad]
    Image.fromarray(wide).resize((wide.shape[1], wide.shape[0]), Image.BICUBIC).save(
        args.out / f"{args.scene}_{args.wanted}_context.png")

    report = {"scene": args.scene, "class": args.wanted, "gt_instance": instance,
              "gt_support": int(len(members)), "views": pixels, "arms": {}}
    for pair in args.arms:
        name, directory = pair.split("=", 1)
        payload = json.loads((Path(directory) / args.scene / "output.json").read_text())
        predicted = np.asarray(payload["point_labels"], dtype=np.int64)
        best_iou, best_id = 0.0, None
        for value in np.unique(predicted[members]):
            if value < 0:
                continue
            block = predicted == value
            shared = int(np.count_nonzero(block & (truth == instance)))
            union = int(np.count_nonzero(block)) + len(members) - shared
            iou = shared / max(union, 1)
            if iou > best_iou:
                best_iou, best_id = iou, int(value)
        label = None if best_id is None else payload["instances"].get(str(best_id), {}).get("class")
        report["arms"][name] = {"iou": round(best_iou, 3), "pred_class": label}
    (args.out / f"{args.scene}_{args.wanted}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
