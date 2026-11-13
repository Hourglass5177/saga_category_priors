"""Assemble residual fragments into object hypotheses with a class-dependent radius.

Mask evidence only reaches about a quarter of the residual material, so association has to come
from somewhere else. This uses the class prior to decide *how far apart two fragments may be and
still belong to one object*: two blocks merge when their centres sit within the typical extent of
a class that both of them look like. That is the teacher's idea applied where it can still matter --
category knowledge governing the grouping, not the acceptance of single blocks.

    python tools/class_assemble.py --scenes ../scratch/dev_space.json \
        --predictions ../outputs/all70 --clip-scores ../outputs/blob_scores_all.json \
        --mode class --output ../outputs/asm_class.json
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
from tools.noise_rescue import ordered_blobs, prior_name  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--clip-scores", type=Path, required=True)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--mode", choices=("class", "fixed", "shuffle"), default="class")
    parser.add_argument("--scale-factor", type=float, default=1.0,
                        help="merge radius as a multiple of the class's typical extent")
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--link", type=float, default=0.03)
    parser.add_argument("--min-points", type=int, default=40)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree
    from tools.class_scale_cluster import prior_scales as scales_of

    scales = {prior_name(k): v for k, v in scales_of(args.priors).items()}
    median_scale = float(np.median(list(scales.values()))) if scales else 0.5
    scores = json.loads(args.clip_scores.read_text(encoding="utf-8"))
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rng = np.random.default_rng(args.seed)
    if args.mode == "shuffle" and scales:
        keys = sorted(scales)
        shuffled = dict(zip(keys, rng.permutation([scales[k] for k in keys])))
    else:
        shuffled = None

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
        noise = np.flatnonzero(labels < 0)
        blocks = [noise[local] for local in ordered_blobs(xyz[noise], args.link,
                                                          args.min_points)]
        if len(blocks) < 2:
            continue
        centres = np.asarray([xyz[b].mean(axis=0) for b in blocks])
        distributions = []
        for index in range(len(blocks)):
            entry = scores.get(scene, {}).get(str(index))
            if not entry:
                distributions.append({})
                continue
            weights = np.exp(np.asarray(entry["scores"], float) - np.max(entry["scores"]))
            weights /= weights.sum()
            distributions.append({prior_name(n): float(w)
                                  for n, w in zip(entry["classes"], weights)})

        parent = list(range(len(blocks)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        tree = cKDTree(centres)
        for left, right in tree.query_pairs(6.0 * median_scale, output_type="ndarray"):
            gap = float(np.linalg.norm(centres[left] - centres[right]))
            q_left, q_right = distributions[left], distributions[right]
            if args.mode == "fixed" or not q_left or not q_right:
                radius = median_scale
            else:
                shared = {k: (q_left[k] * q_right[k]) ** 0.5 for k in q_left if k in q_right}
                if not shared:
                    continue
                best = max(shared, key=shared.get)
                radius = scales.get(best, median_scale)
                if shuffled is not None:
                    radius = shuffled.get(best, median_scale)
            if gap <= args.scale_factor * radius:
                ra, rb = find(int(left)), find(int(right))
                if ra != rb:
                    parent[rb] = ra

        groups = defaultdict(list)
        for index in range(len(blocks)):
            groups[find(index)].append(index)
        for members in groups.values():
            points = np.concatenate([blocks[i] for i in members])
            inside = truth[points]
            values = inside[inside > 0]
            if not len(values):
                continue
            unique, counts = np.unique(values, return_counts=True)
            best_gt = int(unique[np.argmax(counts)])
            own = np.flatnonzero(truth == best_gt)
            rows.append({"scene": scene, "gt": best_gt, "blocks": len(members),
                         "support": int(len(points)),
                         "coverage": round(float(np.count_nonzero(inside == best_gt) / max(len(own), 1)), 4),
                         "purity": round(float(counts.max() / len(points)), 4)})
        print(f"{scene}: {len(blocks)} 块 -> {len(groups)} 组", flush=True)

    good = [row for row in rows if row["coverage"] >= args.iou and row["purity"] >= 0.5]
    targets = {(row["scene"], row["gt"]) for row in good}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"mode": args.mode, "scale_factor": args.scale_factor,
                                       "hypotheses": len(rows), "assembled": sum(1 for r in rows if r["blocks"] > 1),
                                       "recovered_targets": len(targets), "rows": rows},
                                      ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"mode": args.mode, "hypotheses": len(rows),
                      "assembled": sum(1 for r in rows if r["blocks"] > 1),
                      "recovered_targets": len(targets)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
