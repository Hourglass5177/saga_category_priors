"""Link residual blocks into object hypotheses by the masks they agree on, not by distance.

Distance merges whatever is close, which is why the 8 cm run diluted purity: a cup touching a
saucer becomes one block. This tool uses the photographs instead. Every residual block is seen
in a few views; in each view it is explained by one automatic mask. Two blocks belong to the same
object when they keep landing on the *same* mask across views -- the identity of the mask is the
evidence, not the gap between them.

    python tools/fragment_link.py --scenes ../scratch/dev_space.json --predictions ../outputs/all70 \
        --masks ../amg_masks --gt ../outputs/gt --output ../outputs/link_dev.json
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

from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from tools.noise_rescue import ordered_blobs  # noqa: E402
from tools.seed_proposer import pca_extents  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--views", type=int, default=6)
    parser.add_argument("--min-pixels", type=int, default=20)
    parser.add_argument("--min-cover", type=float, default=0.6,
                        help="a block votes for a mask when this share of it lies inside")
    parser.add_argument("--mask-iou", type=float, default=0.5,
                        help="two masks count as one region above this overlap")
    parser.add_argument("--share", type=int, default=2,
                        help="views in which two blocks must pick the same mask to be linked")
    parser.add_argument("--link", type=float, default=0.03)
    parser.add_argument("--min-points", type=int, default=40)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from gaussian_renderer import render_with_max_contributor
    from postprocess import _load_cameras
    from scene import GaussianModel
    from scipy.spatial import cKDTree
    from tools.render_instances import build_args

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    report = []
    vote_stats = []
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        gt_path = args.gt / f"{scene}.npz"
        if not source.is_file() or not gt_path.is_file():
            continue
        payload = json.loads(source.read_text())
        labels = np.asarray(payload["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]

        noise = np.flatnonzero(labels < 0)
        blocks = [noise[local] for local in ordered_blobs(xyz[noise], args.link,
                                                          args.min_points)]
        if not blocks:
            continue
        owner = np.full(len(xyz), -1, dtype=np.int64)
        for index, members in enumerate(blocks):
            owner[members] = index

        runtime = build_args(args.xyz_root / scene)
        degree = runtime.sh_degree
        with open(runtime.point_cloud_path, "rb") as handle:
            header = handle.read(4096).decode("latin-1")
        if header.count("f_rest_"):
            degree = int(round((header.count("f_rest_") / 3 + 1) ** 0.5)) - 1
        model = GaussianModel(degree)
        model.load_ply(runtime.point_cloud_path)
        cameras = _load_cameras(runtime)
        step = max(1, len(cameras) // max(args.views, 1))
        chosen = cameras[::step][: args.views]

        # per view: which mask explains each block, so blocks can be compared on mask identity
        votes: dict[int, dict[int, int]] = defaultdict(dict)
        picks: dict[int, int] = {}
        links: dict[tuple[int, int], int] = {}
        with torch.no_grad():
            background = torch.zeros(3, dtype=torch.float32, device="cuda")
            for view_index, camera in enumerate(chosen):
                mask_path = args.masks / scene / f"{camera.image_name}.pt"
                if not mask_path.is_file():
                    continue
                stack = np.asarray(torch.load(mask_path, map_location="cpu",
                                              weights_only=False), dtype=bool)
                if stack.shape[1:] != (camera.image_height, camera.image_width):
                    continue
                flat = stack.reshape(len(stack), -1)
                render = render_with_max_contributor(camera, model, runtime, background)
                contributor = render["max_contributor"].detach().cpu().numpy().reshape(-1)
                contribution = render["max_contribute"].detach().cpu().numpy().reshape(-1)
                owned = np.full(len(contributor), -1, dtype=np.int64)
                keep = contribution > 0
                owned[keep] = owner[contributor[keep]]
                areas = flat.sum(axis=1)
                for index in np.unique(owned[owned >= 0]).tolist():
                    pixels = np.flatnonzero(owned == index)
                    if len(pixels) < args.min_pixels:
                        continue
                    # containment, not IoU: a small fragment inside a big mask has a tiny
                    # IoU no matter how well the mask explains it
                    inside = flat[:, pixels].sum(axis=1)
                    cover = inside / max(len(pixels), 1)
                    best = int(np.argmax(cover))
                    if cover[best] >= args.min_cover:
                        votes[index][view_index] = best
                        picks[index] = best

                # two blocks belong together when the masks that explain them cover the same
                # image region, not when they happen to carry the same mask index: a fragment
                # and its object's body usually land on different masks of the same area
                chosen = sorted(picks)
                masks_used = sorted(set(picks.values()))
                sampled = flat[:, ::8].astype(np.float32)
                overlap = {}
                for a in masks_used:
                    for b in masks_used:
                        if a > b:
                            continue
                        inter = float(sampled[a] @ sampled[b])
                        union = float(sampled[a].sum() + sampled[b].sum() - inter)
                        overlap[(a, b)] = inter / max(union, 1.0)
                        overlap[(b, a)] = overlap[(a, b)]
                for i, left in enumerate(chosen):
                    for right in chosen[i + 1:]:
                        pair = (min(left, right), max(left, right))
                        if overlap[(picks[left], picks[right])] >= args.mask_iou:
                            links[pair] = links.get(pair, 0) + 1
                picks.clear()

        parent = list(range(len(blocks)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for (left, right), count in sorted(links.items()):
            if count < args.share:
                continue
            ra, rb = find(left), find(right)
            if ra != rb:
                parent[rb] = ra
        groups: dict[int, list[int]] = defaultdict(list)
        for index in range(len(blocks)):
            groups[find(index)].append(index)

        for root, members in groups.items():
            points = np.concatenate([blocks[index] for index in members])
            inside = truth[points]
            values = inside[inside > 0]
            if not len(values):
                continue
            unique, counts = np.unique(values, return_counts=True)
            best_gt = int(unique[np.argmax(counts)])
            own = np.flatnonzero(truth == best_gt)
            coverage = float(np.count_nonzero(inside == best_gt) / max(len(own), 1))
            purity = float(counts.max() / len(points))
            report.append({"scene": scene, "blocks": len(members), "support": int(len(points)),
                           "gt": best_gt, "coverage": round(coverage, 4),
                           "purity": round(purity, 4),
                           "assembled": len(members) > 1,
                           "extent": round(float(np.max(pca_extents(xyz[points]))), 4)})
        print(f"{scene}: {len(blocks)} 块 -> {len(groups)} 个假设，投票 {len(votes)} 块", flush=True)
        vote_stats.append((len(blocks), len(votes), len(groups)))

    rows = report
    reached = [row for row in rows if row["coverage"] >= args.iou and row["purity"] >= 0.5]
    by_gt = {}
    for row in reached:
        key = (row["scene"], row["gt"])
        by_gt[key] = max(by_gt.get(key, 0.0), row["coverage"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"share": args.share, "rows": rows,
                                       "recovered_targets": len(by_gt)},
                                      ensure_ascii=False), encoding="utf-8")
    total_blocks = sum(item[0] for item in vote_stats)
    voted_blocks = sum(item[1] for item in vote_stats)
    print(json.dumps({"hypotheses": len(rows), "assembled": sum(1 for r in rows if r["assembled"]),
                      "recovered_targets": len(by_gt),
                      "blocks": total_blocks, "voted_blocks": voted_blocks,
                      "vote_rate": round(voted_blocks / max(total_blocks, 1), 4)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
