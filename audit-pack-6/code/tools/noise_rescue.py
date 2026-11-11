"""Rescue small objects that the clusterer threw away as noise.

The original motivation for this whole line was concrete: a single clustering resolution
treats small objects as noise. Everything we tried afterwards went the other way round --
using the priors to *reject* or to *generate* instances -- and all of it failed. This tool
does the additive version that the motivation actually implies:

    points the clusterer left as -1 are grouped into compact blobs;
    a blob whose extent fits some class's size prior is kept as an instance of that class.

Nothing is ever removed, so the existing instances cannot get worse; the only question is
whether the rescued blobs are real small objects.

    python tools/noise_rescue.py --predictions ../outputs/tile0.8_clip \
        --scenes ../scratch/scenes6f.json --output ../outputs/rescued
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

from category_priors.evaluator import load_ply_xyz  # noqa: E402
from tools.class_scale_cluster import prior_name, prior_scales  # noqa: E402
from tools.seed_proposer import pca_extents  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def blob_labels(xyz: np.ndarray, link: float, min_points: int) -> np.ndarray:
    """Connected components of the noise points, merged when closer than ``link``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if not len(xyz):
        return np.zeros(0, dtype=np.int64)
    pairs = cKDTree(xyz).query_pairs(link, output_type="ndarray")
    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                           shape=(len(xyz), len(xyz)))
    else:
        graph = coo_matrix((len(xyz), len(xyz)))
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=count)
    labels[sizes[labels] < min_points] = -1
    return labels.astype(np.int64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--link", type=float, default=0.03, help="metres between noise points")
    parser.add_argument("--min-points", type=int, default=20)
    parser.add_argument("--max-ratio", type=float, default=3.0,
                        help="rescue only if the blob's longest axis is within this factor "
                             "of the class's typical longest axis")
    parser.add_argument("--max-aspect", type=float, default=3.0,
                        help="reject filaments: longest axis over middle axis above this")
    parser.add_argument("--min-gap", type=float, default=0.0,
                        help="skip blobs closer than this to an already assigned instance")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.class_posterior import load_fusion_priors

    priors = load_fusion_priors(args.priors)
    scales = prior_scales(args.priors)
    names = list(priors.names)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rescued_total = 0
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        payload = json.loads(source.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        noise = np.flatnonzero(labels < 0)
        assigned_tree = None
        if args.min_gap > 0 and np.any(labels >= 0):
            from scipy.spatial import cKDTree
            assigned_tree = cKDTree(xyz[labels >= 0])
        rescued = 0
        next_id = int(labels.max()) + 1 if len(labels) else 0
        if len(noise):
            blobs = blob_labels(xyz[noise], args.link, args.min_points)
            for value in [int(v) for v in np.unique(blobs) if v >= 0]:
                members = noise[blobs == value]
                extents = np.sort(pca_extents(xyz[members]))[::-1]
                longest = float(extents[0])
                aspect = float(extents[0] / max(extents[1], 1e-6))
                if aspect > args.max_aspect:
                    continue          # a sliver is surface debris, not a small object
                # the class whose typical longest axis is closest in log-ratio to this blob
                ratios = {name: abs(np.log(max(longest, 1e-6) / max(scale, 1e-6)))
                          for name, scale in scales.items()}
                best_name = min(ratios, key=ratios.get) if ratios else None
                if best_name is None or ratios[best_name] > np.log(args.max_ratio):
                    continue
                if assigned_tree is not None:
                    # a blob hugging an existing instance is its debris, not a missed object
                    gap, _ = assigned_tree.query(xyz[members[:: max(1, len(members) // 64)]],
                                                 k=1, workers=-1)
                    if float(np.min(gap)) < args.min_gap:
                        continue
                labels[members] = next_id
                payload["instances"][str(next_id)] = {
                    "class": best_name, "rescue": "noise", "support": int(len(members))}
                next_id += 1
                rescued += 1
            payload["point_labels"] = labels.tolist()
        target = args.out / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        rescued_total += rescued
        print(f"{scene}: noise={len(noise)} rescued={rescued}", flush=True)

    print(json.dumps({"scenes": len(scenes), "rescued": rescued_total}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
