"""Is the small object even covered by a 2D mask? Camera-visible ground truth.

Every post-processing rescue attempt failed, and the remaining question is where
the loss happens: in the detector that never produced a mask over the object, or
in the 3-D lifting that failed to assemble one. This check answers it without any
new data.

For a ground-truth instance, its **visible pixels** in a frame are exactly the
pixels whose max-contributor Gaussian belongs to that instance. Those pixels are
visibility-aware 2-D ground truth. Coverage is the best intersection of any
detector mask with them.

    python tools/check_mask_coverage.py --trace <b0>/trace-instances.csv \
        --saga-root /root/autodl-tmp/saga/data/scannet-saga \
        --gt /root/autodl-tmp/outputs/b0-20261029/gt \
        --output /root/autodl-tmp/outputs/mask-coverage.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arguments import ModelParams, PipelineParams  # noqa: E402
from category_priors.candidate_bank import SAGA20_CLASSES  # noqa: E402
from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from category_priors.semantic_voting import load_mask_and_labels  # noqa: E402
from gaussian_renderer import render_with_max_contributor  # noqa: E402
from postprocess import DEFAULT_CLASSES, _load_cameras  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402

SUPPORT_LIMIT = 1500
TOP_VIEWS = 3
COVERAGE_HIT = 0.5


def build_args(scene_root: Path):
    parser = argparse.ArgumentParser()
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parsed = parser.parse_args([])
    args = argparse.Namespace(**vars(model.extract(parsed)))
    args.__dict__.update(vars(pipeline.extract(parsed)))
    args.sh_degree = 0
    args.images_path = str(scene_root / "fastRecon/dense/sparse/0/images")
    args.sparse_path = str(scene_root / "fastRecon/dense/sparse/0")
    args.masks_path = str(scene_root / "saga/masks")
    args.labels_path = str(scene_root / "saga/labels")
    args.white_background = False
    args.classes = list(DEFAULT_CLASSES)
    return args


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--scenes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    taxonomy = json.loads((ROOT / "category_priors/default_taxonomy.json").read_text(encoding="utf-8"))
    canonical = [name.lower() for name in taxonomy["canonical_classes"]]
    rows = list(csv.DictReader(args.trace.open(encoding="utf-8")))
    targets = []
    for row in rows:
        index = int(row["category"])
        if not (0 <= index < len(canonical)):
            continue
        if int(row["gaussians"]) >= SUPPORT_LIMIT:
            continue
        targets.append(dict(scene=row["scene"], instance=int(row["instance"]),
                            class_name=canonical[index], support=int(row["gaussians"])))
    by_scene = {}
    for target in targets:
        by_scene.setdefault(target["scene"], []).append(target)
    print(f"{len(targets)} low-support instances in {len(by_scene)} scenes")

    results = []
    for index, (scene, items) in enumerate(sorted(by_scene.items()), 1):
        scene_root = args.saga_root / scene
        argv = build_args(scene_root)
        cameras = _load_cameras(argv)
        gs_model = GaussianModel(0)
        gs_model.load_ply(str(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"))
        for value in vars(gs_model).values():
            if isinstance(value, torch.Tensor) and value.is_leaf:
                value.requires_grad_(False)
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        xyz = gs_model.get_xyz.detach().cpu().numpy()
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        gaussian_gt = np.zeros(len(xyz), dtype=np.int64)
        gaussian_gt[mapped] = ground.instance[nearest[mapped]]

        cache: OrderedDict = OrderedDict()

        def get_map(camera):
            if camera.image_name in cache:
                cache.move_to_end(camera.image_name)
                return cache[camera.image_name]
            render = render_with_max_contributor(camera, gs_model, argv, background)
            contributor = render["max_contributor"].detach().cpu().long()
            weight = render["max_contribute"].detach().cpu()
            total = int(gs_model.get_xyz.shape[0])
            usable = ((contributor >= 0) & (contributor < total)
                      & torch.isfinite(weight) & (weight > 0))
            cache[camera.image_name] = (contributor.numpy(), usable.numpy())
            while len(cache) > 4:
                cache.popitem(last=False)
            return cache[camera.image_name]

        for item in items:
            mine = np.flatnonzero(gaussian_gt == item["instance"])
            if not len(mine):
                results.append({**item, "visible_views": 0, "best_coverage": 0.0,
                                "covered": False, "mask_class": None, "class_match": False})
                continue
            # Rank frames by projected pixel count instead of rendering everything.
            scored = []
            for camera in cameras:
                matrix = camera.full_proj_transform.detach().cpu().numpy()
                points = np.concatenate((xyz[mine], np.ones((len(mine), 1))), axis=1) @ matrix
                depth = points[:, 3]
                good = np.abs(depth) > 1e-6
                if good.sum() < 3:
                    continue
                ndc = points[good, :3] / depth[good][:, None]
                inside = ((np.abs(ndc[:, 0]) <= 1) & (np.abs(ndc[:, 1]) <= 1)).mean()
                if inside < 0.6:
                    continue
                scored.append((-inside, camera.image_name, camera))
            scored.sort()
            best, best_class, views = 0.0, None, 0
            for _, _, camera in scored[:TOP_VIEWS]:
                pair = load_mask_and_labels(argv, camera)
                if pair is None:
                    continue
                masks, labels = pair
                masks = masks.numpy()
                labels = labels.numpy()
                contributor, usable = get_map(camera)
                visible = usable & np.isin(contributor, mine)
                if visible.sum() < 20:
                    continue
                views += 1
                for position, mask in enumerate(masks):
                    pixel = int((mask & visible).sum())
                    if not pixel:
                        continue
                    coverage = pixel / max(int(visible.sum()), 1)
                    if coverage > best:
                        best = coverage
                        best_class = DEFAULT_CLASSES[int(labels[position])] if position < len(labels) else None
            results.append({**item, "visible_views": views,
                            "best_coverage": round(float(best), 3),
                            "covered": bool(best >= COVERAGE_HIT),
                            "mask_class": best_class,
                            "class_match": bool(best_class == item["class_name"])})
        print(f"[{index}/{len(by_scene)}] {scene}: {len(items)} targets", flush=True)

    covered = sum(1 for row in results if row["covered"])
    matched = sum(1 for row in results if row["covered"] and row["class_match"])
    payload = {"support_limit": SUPPORT_LIMIT, "targets": len(results),
               "covered_at_0_5": covered, "covered_and_class_match": matched,
               "fraction_covered": round(covered / len(results), 4) if results else 0.0,
               "fraction_class_match": round(matched / len(results), 4) if results else 0.0,
               "rows": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("targets", "covered_at_0_5",
                                              "covered_and_class_match", "fraction_covered")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
