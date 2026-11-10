"""Pick, per instance, which tiling scale to believe -- with each class's own size prior.

A fixed tile size is one assumption imposed on every class, but the classes this pipeline
must name differ in size by one to two orders of magnitude: a socket spans a few centimetres,
a table a couple of metres. Tiling fine (1.5 m) keeps sockets whole and shatters tables;
tiling coarse (3.5 m) does the reverse, so either fixed scale is wrong for one end of the
vocabulary.

Where the two scales describe the same Gaussians, "which tiling saw it right" is therefore a
per-class question, and the size prior answers it: the contested region keeps the reading
under which its own class's principal extents are the more plausible ones. A fine win takes
the region it shares with the coarse instance, so a contested object is not left split between
the two scales. The output is a normal prediction directory, so every number stays comparable
to the single-scale runs.

    python tools/class_scale_select.py --fine ../outputs/merged_a0 --coarse ../outputs/tile3.5_amg \
        --scenes ../scratch/scenes6f.json --xyz-root <saga-root> \
        --priors configs/baseline/metric-priors-train-v2.json --out ../outputs/class_scaled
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

from category_priors.class_posterior import ALIAS, gaussian_logpdf  # noqa: E402
from tools.cross_scale_fuse import instances_of  # noqa: E402
from tools.seed_proposer import pca_extents  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def size_loglik(points: np.ndarray, class_name: str, priors) -> float:
    """Log-likelihood of one body's principal extents under one class's size prior.

    The class name is CLIP's SAGA20 name while the prior's rows carry ScanNet200 names, so
    the alias table the fusion already uses locates the row.
    """
    log_dims = np.log(np.maximum(pca_extents(points), 1e-4))
    name = ALIAS.get(class_name.lower(), class_name.lower())
    if name not in priors.names:
        return None           # the prior never measured this class: it cannot arbitrate
    return float(gaussian_logpdf(log_dims, priors.mean, priors.covariance)[
        priors.names.index(name)])


def select(fine: dict, coarse: dict, xyz: np.ndarray, priors,
           overlap: float) -> tuple[dict, int, int]:
    """Arbitrate the two scale partitions of one scene and rebuild its payload."""
    coarse_labels = np.asarray(coarse["point_labels"], dtype=np.int64)
    coarse_ids = instances_of(coarse_labels)
    fine_ids = instances_of(np.asarray(fine["point_labels"], dtype=np.int64))
    labels = coarse_labels.copy()
    entries = {value: coarse["instances"][str(value)] for value in coarse_ids}
    next_id = max(coarse_ids, default=-1) + 1
    fine_kept = coarse_kept = 0
    for fine_id, members in fine_ids.items():
        entry = fine["instances"][str(fine_id)]
        shared, host = max(((int(np.count_nonzero(coarse_labels[members] == other)), other)
                           for other in coarse_ids), default=(0, -1))
        if shared / len(members) < overlap:      # nothing coarse competes: fine stands
            labels[members] = next_id
            entries[next_id] = entry
            next_id += 1
            fine_kept += 1
            continue
        fine_likelihood = size_loglik(xyz[members], entry["class"], priors)
        coarse_likelihood = size_loglik(xyz[coarse_ids[host]], entries[host]["class"], priors)
        if fine_likelihood is None or coarse_likelihood is None:
            coarse_kept += 1                     # no statistics to arbitrate: keep the baseline
            continue
        if fine_likelihood <= coarse_likelihood:
            coarse_kept += 1                     # the whole body is the better object
            continue
        # the fine reading wins the region it shares with the coarse instance, not just its
        # own members: otherwise a big object stays split between the two scales
        labels[np.concatenate((members, coarse_ids[host]))] = next_id
        entries[next_id] = entry
        next_id += 1
        fine_kept += 1

    used, inverse = np.unique(labels, return_inverse=True)
    return ({**coarse,
             "point_labels": (inverse - int(np.count_nonzero(used < 0))).tolist(),
             "instances": {str(index): entries[value]
                           for index, value in enumerate(used[used >= 0])}},
            fine_kept, coarse_kept)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fine", type=Path, required=True, help="fine-tiling predictions")
    parser.add_argument("--coarse", type=Path, required=True, help="coarse-tiling predictions")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--overlap", type=float, default=0.5,
                        help="share of a fine instance inside one coarse instance that makes "
                             "the two readings compete")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from category_priors.class_posterior import load_fusion_priors
    from category_priors.evaluator import load_ply_xyz

    priors = load_fusion_priors(args.priors)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    stats = {"scenes": 0, "fine_kept": 0, "coarse_kept": 0}
    for scene in scenes:
        fine_path = args.fine / scene / "output.json"
        coarse_path = args.coarse / scene / "output.json"
        if not (fine_path.is_file() and coarse_path.is_file()):
            continue
        xyz = load_ply_xyz(args.xyz_root / scene /
                           "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        payload, fine_kept, coarse_kept = select(
            json.loads(fine_path.read_text(encoding="utf-8")),
            json.loads(coarse_path.read_text(encoding="utf-8")), xyz, priors, args.overlap)
        payload["class_scale_select"] = {"overlap": args.overlap,
                                         "fine_kept": fine_kept,
                                         "coarse_kept": coarse_kept}
        target = args.out / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        stats["scenes"] += 1
        stats["fine_kept"] += fine_kept
        stats["coarse_kept"] += coarse_kept
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
