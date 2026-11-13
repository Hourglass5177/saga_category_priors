"""Assemble residual fragments by surface agreement instead of distance.

Distance cannot separate "two pieces of one object" from "two objects that happen to touch":
their gap distributions overlap. Surface orientation can. Two blocks that continue the same
plane, or keep a consistent normal, belong together even across a gap; a cup next to a
tablecloth shares no surface orientation at all.

    python tools/coplanar_assemble.py --scenes ../scratch/dev_space.json \
        --predictions ../outputs/all70 --output ../outputs/cop_dev.json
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

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def surface(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit normal and plane residual of a block, from its own PCA."""
    if len(points) < 4:
        return np.array([0.0, 0.0, 0.0]), 1.0
    centred = points - points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(centred.T))
    order = np.argsort(values)
    normal = vectors[:, order[0]]
    residual = float(np.sqrt(max(values[order[0]], 0.0)) / (np.linalg.norm(points.std(axis=0)) + 1e-9))
    return normal / (np.linalg.norm(normal) + 1e-9), residual


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--link", type=float, default=0.03)
    parser.add_argument("--min-points", type=int, default=40)
    parser.add_argument("--max-gap", type=float, default=0.06,
                        help="surface gap between blocks, not centroid distance")
    parser.add_argument("--max-angle", type=float, default=25.0)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--clip-scores", type=Path, default=None)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--oracle", type=Path, default=None,
                        help="oracle_*.json; lets the run say which targets only assembly can reach")
    parser.add_argument("--fragment-model", type=Path, default=None,
                        help="fragment_model.json; sizes are then judged as fragments, not objects")
    parser.add_argument("--sigma-k", type=float, default=2.0)
    parser.add_argument("--max-extent-factor", type=float, default=1.5,
                        help="a hypothesis may not grow past this multiple of its class extent")
    parser.add_argument("--size-ratio", type=float, default=2.0,
                        help="hypothesis extent must sit within this factor of the class extent")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree
    from tools.noise_rescue import prior_name
    from tools.class_scale_cluster import prior_scales as scales_of

    scales = {prior_name(k): v for k, v in scales_of(args.priors).items()}
    fragment = (json.loads(args.fragment_model.read_text(encoding="utf-8"))
                if args.fragment_model is not None and args.fragment_model.is_file() else None)


    def fragment_window(class_name, support):
        """Conditional size window: how big is *a piece* of this class with this support."""
        entry = (fragment or {}).get("classes", {}).get(class_name)
        if entry is None:
            return None
        typical = float(entry.get("n_support") or 0.0)
        if typical <= 0:
            return None
        share = min(1.0, max(0.25, float(support) / typical))
        buckets = entry.get("v") or {}
        if not buckets:
            return None
        closest = min(buckets, key=lambda key: abs(float(key) - share))
        return float(buckets[closest]["mu"]), float(max(buckets[closest]["sigma"], 1e-3))
    scores = (json.loads(args.clip_scores.read_text(encoding="utf-8"))
              if args.clip_scores is not None and args.clip_scores.is_file() else None)

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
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
        block_class = {}
        for index, members in enumerate(blocks):
            entry_block = (scores or {}).get(scene, {}).get(str(index)) if scores else None
            if entry_block:
                pick = int(np.argmax(entry_block["scores"]))
                block_class[index] = prior_name(entry_block["classes"][pick])
        median_local = float(np.median([scales[k] for k in block_class.values() if k in scales])) if any(k in scales for k in block_class.values()) else 0.5
        normals, centres = [], []
        for members in blocks:
            normal, _ = surface(xyz[members])
            normals.append(normal)
            centres.append(xyz[members].mean(axis=0))
        centres = np.asarray(centres)
        parent = list(range(len(blocks)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        limit = np.cos(np.deg2rad(args.max_angle))
        pooled = {index: xyz[blocks[index]] for index in range(len(blocks))}
        # candidate pairs by centroid, then the decisive test on the *surface* gap: two long
        # fragments of one object can have centroids half a metre apart while touching at 3 cm
        candidates = []
        for left, right in cKDTree(centres).query_pairs(1.0, output_type="ndarray"):
            gap = float(cKDTree(xyz[blocks[left]]).query(xyz[blocks[right]], k=1,
                                                         workers=-1)[0].min())
            if gap > args.max_gap:
                continue
            agreement = abs(float(normals[left] @ normals[right]))
            if agreement < limit:
                continue
            candidates.append((gap, int(left), int(right)))
        # closest pairs first, and a merge is refused once the hypothesis outgrows the size a
        # member of its class can have -- otherwise coplanarity walks along a whole wall
        for _, left, right in sorted(candidates):
            ra, rb = find(left), find(right)
            if ra == rb:
                continue
            merged = np.concatenate([pooled[ra], pooled[rb]])
            extent = float(np.max(merged.max(axis=0) - merged.min(axis=0)))
            cap_class = block_class.get(left) or block_class.get(right)
            cap = (scales.get(cap_class) if cap_class else None) or median_local
            if extent > args.max_extent_factor * cap:
                continue
            parent[rb] = ra
            pooled[ra] = merged
            pooled.pop(rb, None)

        groups = defaultdict(list)
        for index in range(len(blocks)):
            groups[find(index)].append(index)
        for members in groups.values():
            entry = scores.get(scene, {}) if scores else {}
            total_q = defaultdict(float)
            for index in members:
                block_score = entry.get(str(index))
                if not block_score:
                    continue
                weights = np.exp(np.asarray(block_score["scores"], float)
                                 - np.max(block_score["scores"]))
                weights /= weights.sum()
                for name, weight in zip(block_score["classes"], weights):
                    total_q[prior_name(name)] += float(weight)
            top = max(total_q, key=total_q.get) if total_q else None
            mass = total_q.get(top, 0.0) if top else 0.0
            points = np.concatenate([blocks[i] for i in members])
            inside = truth[points]
            values = inside[inside > 0]
            if not len(values):
                continue
            unique, counts = np.unique(values, return_counts=True)
            best_gt = int(unique[np.argmax(counts)])
            own = np.flatnonzero(truth == best_gt)
            rows.append({"scene": scene, "gt": best_gt, "blocks": len(members),
                         "coverage": round(float(np.count_nonzero(inside == best_gt) / max(len(own), 1)), 4),
                         "purity": round(float(counts.max() / len(points)), 4),
                         "class": top, "mass": round(mass, 4), "support": int(len(points)),
                         "extent": round(float(np.max(xyz[points].max(axis=0) - xyz[points].min(axis=0))), 4)})
        print(f"{scene}: {len(blocks)} 块 -> {len(groups)} 组", flush=True)

    good = [row for row in rows if row["coverage"] >= args.iou and row["purity"] >= 0.5]
    targets = {(row["scene"], row["gt"]) for row in good}

    def size_ok(row):
        scale = scales.get(row["class"]) if row["class"] else None
        if scale is None or scale <= 0:
            return False
        if fragment is not None:
            window = fragment_window(row["class"], row["support"])
            if window is not None:
                mu, sigma = window
                distance = abs(np.log(row["extent"]) - (np.log(scale) + mu))
                return bool(distance <= args.sigma_k * sigma)
        ratio = row["extent"] / scale
        return 1.0 / args.size_ratio <= ratio <= args.size_ratio

    kept = [row for row in good if size_ok(row)]
    kept_targets = {(row["scene"], row["gt"]) for row in kept}
    oracle_targets = set()
    if args.oracle is not None and args.oracle.is_file():
        oracle_targets = {(row["scene"], row["gt"]) for row in
                          json.loads(args.oracle.read_text(encoding="utf-8"))["rows"]
                          if row["verdict"] == "assembly"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    overlap = ({"oracle_assembly_targets": len(oracle_targets),
                "recovered_by_assembly": len(targets & oracle_targets),
                "recovered_after_size_check": len(kept_targets & oracle_targets)}
               if oracle_targets else {})
    args.output.write_text(json.dumps({"max_gap": args.max_gap, "max_angle": args.max_angle,
                                       "hypotheses": len(rows),
                                       "assembled": sum(1 for r in rows if r["blocks"] > 1),
                                       "recovered_targets": len(targets),
                                       "recovered_after_size_check": len(kept_targets),
                                       "oracle_overlap": overlap, "rows": rows},
                                      ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"max_gap": args.max_gap, "hypotheses": len(rows),
                      "assembled": sum(1 for r in rows if r["blocks"] > 1),
                      "recovered_targets": len(targets),
                      "recovered_after_size_check": len(kept_targets),
                      "oracle_overlap": overlap}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
