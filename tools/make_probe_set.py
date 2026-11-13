"""Build the positive and negative candidates the view-consensus score is judged on.

Positives are ground-truth target instances; negatives are noise blobs that overlap almost
nothing in the annotations, i.e. the debris the rescue rule is supposed to reject. Both are
written as one ``output.json`` per scene so the existing vote tool can score them unchanged.

    python tools/make_probe_set.py --scenes ../scratch/dev_space.json --limit 24 \
        --predictions ../outputs/all70 --output ../outputs/probe_set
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

from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from category_priors.taxonomy import load_taxonomy  # noqa: E402
from tools.noise_rescue import ordered_blobs  # noqa: E402
from tools.target_eval import _vertex_instance_classes  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
BLOB_BASE = 100000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--limit", type=int, default=24,
                        help="maximum candidates per scene, keep the run cheap")
    parser.add_argument("--link", type=float, default=0.03)
    parser.add_argument("--min-points", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    classes = [str(name) for name in load_taxonomy().canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    kept = 0
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        labels = np.asarray(json.loads(source.read_text())["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, classes)

        probe = np.full(len(xyz), -1, dtype=np.int64)
        entries = {}
        positives = [int(v) for v, name in gt_classes.items() if name in set(classes)]
        for instance in positives[: args.limit]:
            members = np.flatnonzero(truth == instance)
            if len(members) < 80:
                continue
            probe[members] = instance
            entries[str(instance)] = {"class": gt_classes[instance], "kind": "gt"}

        noise = np.flatnonzero(labels < 0)
        taken = 0
        for index, local in enumerate(ordered_blobs(xyz[noise], args.link, args.min_points)):
            if taken >= args.limit:
                break
            members = noise[local]
            overlap = float(np.mean(truth[members] > 0))
            if overlap > 0.1:
                continue
            probe[members] = BLOB_BASE + taken
            entries[str(BLOB_BASE + taken)] = {"class": "debris", "kind": "noise"}
            taken += 1
        if not entries:
            continue
        target = args.output / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(
            json.dumps({"point_labels": probe.tolist(), "instances": entries},
                       ensure_ascii=False), encoding="utf-8")
        kept += 1
        print(f"{scene}: {len(entries)} 个候选", flush=True)
    print(json.dumps({"scenes": kept}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
