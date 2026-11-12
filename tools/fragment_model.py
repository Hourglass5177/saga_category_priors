"""How big does a class look when only part of it survives?

The rescue rule compares a noise blob's extent with the *complete* object's typical extent, but
the blob is a fragment: a 5 cm piece of cup rim is not a 17 cm cup. This tool measures the right
distribution instead. For every ground-truth instance in the development scenes it cuts a
connected piece covering a fraction ``v`` of the instance, as an occlusion would, and records

    r = log(longest axis of the piece) - log(longest axis of the whole instance)

per (class, v). At inference the fragment's own support estimates ``v`` and the compatibility
window becomes the *conditional* size window.

Only dev scenes are read; the holdout scenes stay untouched.

    python tools/fragment_model.py --split ../outputs/split_space.json --part dev \
        --output ../outputs/fragment_model.json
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
from category_priors.taxonomy import load_taxonomy  # noqa: E402
from tools.noise_rescue import prior_name, prior_scales  # noqa: E402
from tools.seed_proposer import pca_extents  # noqa: E402
from tools.target_eval import _vertex_instance_classes  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
FRACTIONS = (0.25, 0.5, 0.75)


def adjacency_of(points: np.ndarray, link: float) -> dict:
    """The instance's own neighbourhood graph, built once and reused by every draw."""
    from scipy.spatial import cKDTree

    adjacency = defaultdict(list)
    for left, right in cKDTree(points).query_pairs(link, output_type="ndarray"):
        adjacency[int(left)].append(int(right))
        adjacency[int(right)].append(int(left))
    return adjacency


def connected_piece(points: np.ndarray, fraction: float, adjacency: dict,
                    rng) -> np.ndarray | None:
    """A spatially connected part of the instance covering roughly ``fraction`` of its points.

    Random subsets keep the full extent (a sparse scatter still spans the whole object), so the
    piece has to grow from one seed through adjacency, which is what a real occlusion leaves.
    """
    count = max(4, int(round(fraction * len(points))))
    seed = int(rng.integers(len(points)))
    seen = {seed}
    frontier = [seed]
    while frontier and len(seen) < count:
        following = []
        for node in frontier:
            for neighbour in adjacency.get(node, ()):
                if neighbour not in seen:
                    seen.add(neighbour)
                    following.append(neighbour)
                    if len(seen) >= count:
                        break
            if len(seen) >= count:
                break
        frontier = following
    if len(seen) < 4:
        return None
    return points[sorted(seen)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--part", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--scenes", type=Path, default=None,
                        help="override the split, mostly for tests")
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--link", type=float, default=0.03)
    parser.add_argument("--min-support", type=int, default=80)
    parser.add_argument("--draws", type=int, default=3,
                        help="connected pieces per (instance, fraction)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    classes = [str(name) for name in load_taxonomy().canonical_classes]
    scales = prior_scales(args.priors)
    if args.scenes is not None:
        scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    else:
        scenes = json.loads(args.split.read_text(encoding="utf-8"))[args.part]
    rng = np.random.default_rng(args.seed)

    ratios: dict[tuple[str, float], list[float]] = defaultdict(list)
    supports: dict[str, list[int]] = defaultdict(list)
    for scene in scenes:
        gt_path = args.gt / f"{scene}.npz"
        if not gt_path.is_file():
            continue
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, classes)
        for instance, name in gt_classes.items():
            key = prior_name(str(name))
            if name is None or key not in scales:
                continue
            members = np.flatnonzero(truth == instance)
            if len(members) < args.min_support:
                continue
            whole = float(np.max(pca_extents(xyz[members])))
            if whole <= 0:
                continue
            supports[key].append(len(members))
            graph = adjacency_of(xyz[members], args.link)
            for fraction in FRACTIONS:
                for _ in range(args.draws):
                    piece = connected_piece(xyz[members], fraction, graph, rng)
                    if piece is None:
                        continue
                    part = float(np.max(pca_extents(piece)))
                    if part <= 0:
                        continue
                    ratios[(key, fraction)].append(float(np.log(part) - np.log(whole)))
        print(f"{scene}: 累计 {len(supports)} 类", flush=True)

    every = [value for values in ratios.values() for value in values]
    payload = {"global": {"mu": float(np.mean(every)) if every else 0.0,
                          "sigma": float(np.std(every)) if every else 0.5,
                          "n": len(every)},
               "link": args.link, "fractions": list(FRACTIONS),
               "part": args.part, "classes": {}}
    for key, values in sorted(supports.items()):
        entry = {"n_support": int(np.median(values)), "s_c": round(scales[key], 4),
                 "instances": len(values), "v": {}}
        for fraction in FRACTIONS:
            bucket = ratios.get((key, fraction), [])
            if len(bucket) < 5:
                entry["v"][f"{fraction:.2f}"] = {"mu": payload["global"]["mu"],
                                                 "sigma": payload["global"]["sigma"],
                                                 "n": len(bucket), "shrink": True}
            else:
                entry["v"][f"{fraction:.2f}"] = {"mu": float(np.mean(bucket)),
                                                 "sigma": float(max(np.std(bucket), 1e-3)),
                                                 "n": len(bucket), "shrink": False}
        payload["classes"][key] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"classes": len(payload["classes"]), "ratios": len(every),
                      "global_mu": round(payload["global"]["mu"], 3),
                      "global_sigma": round(payload["global"]["sigma"], 3)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
