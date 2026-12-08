"""Measure category size priors against GT objects as the pipeline sees them (CPU).

A size prior is only useful if its numbers live on the same scale as the extents the
pipeline measures on a *predicted* instance: robust PCA extents
(``size_prior.robust_extents``) of a set of Gaussians. This tool takes every GT instance
of the given scenes, maps its vertices to Gaussians with the evaluator's rule (nearest
Gaussian within ``--radius``), measures

    gaussian extents   robust extents of the mapped Gaussians (what the gate sees)
    vertex extents     robust extents of the GT mesh vertices (what priors were fitted on)

and scores each prior source on them:

* scale bias per class and axis: ``exp(median(log measured - log prior mean))``;
* recall of the range gate: share of true objects inside ``[mean / tau, mean * tau]``
  (per axis, sorted extents) for several ``tau``; for fitted priors also the share with
  chi2 weight >= ``label_threshold`` (the gate of 2026-12-08);
* specificity: share of GT objects of *other* SAGA20 classes (any size) accepted by a
  small class's range gate -- how much the gate could tell a book from a picture;
* size-only class identification among the small classes (nearest prior mean in log
  space): can size alone name the object?

Use scenes that are not evaluated (ScanNet calibration scenes, ScanNet++ dev scenes).

    python tools/calibrate_size_priors.py --gt <gt_dir> --saga-root <root> --scenes a b ... \
        --prior v2=configs/baseline/metric-priors-train-v2.json \
        --prior v3=configs/priors/scannetpp-v3-holdout.json \
        --prior common=configs/priors/commonsense-sizes.json --output calib.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from category_priors.size_prior import (LABEL_THRESHOLD, PLY, TEACHER_SMALL_CLASSES,  # noqa: E402
                                        PriorTable, robust_extents)

TAUS = (1.5, 2.0, 2.5, 3.0)


def collect_objects(scene: str, gt_dir: Path, saga_root: Path, radius: float,
                    min_vertices: int, names: list[str]) -> list[dict]:
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal

    coords, gt = load_ground_truth_npz(gt_dir / f"{scene}.npz", scene)
    xyz = load_ply_xyz(saga_root / scene / PLY)
    distance, nearest = cKDTree(xyz).query(coords, k=1, distance_upper_bound=radius, workers=-1)
    mapped = np.isfinite(distance) & (nearest < len(xyz))
    objects = []
    for class_id, class_name in enumerate(names):
        class_mask = gt.semantic == class_id
        for instance_id in np.unique(gt.instance[class_mask]):
            if instance_id < 0:
                continue
            mask = class_mask & (gt.instance == instance_id)
            if int(mask.sum()) < min_vertices:
                continue
            gaussians = np.unique(nearest[mask & mapped])
            if len(gaussians) < 4:
                continue
            objects.append({
                "scene": scene, "class": class_name, "vertices": int(mask.sum()),
                "gaussians": int(len(gaussians)),
                "diag_m": round(float(obb_diagonal(coords[mask])), 3),
                "vertex_extents_m": [round(float(v), 4) for v in robust_extents(coords[mask])],
                "gaussian_extents_m": [round(float(v), 4) for v in robust_extents(xyz[gaussians])],
            })
    return objects


def score_source(priors: PriorTable, objects: list[dict], small: tuple[str, ...],
                 domain: str) -> dict:
    key = f"{domain}_extents_m"
    result = {"missing": priors.missing, "classes": {}}
    for name in small:
        entry = priors.table.get(name)
        members = [o for o in objects if o["class"] == name]
        others = [o for o in objects if o["class"] != name]
        row = {"n": len(members)}
        if entry is None:
            result["classes"][name] = row
            continue
        mean = entry[0]
        row["prior_cm"] = [round(100 * math.exp(v), 1) for v in mean]
        if members:
            logs = np.log(np.maximum(np.asarray([o[key] for o in members]), 1e-4))
            row["measured_median_cm"] = [round(100 * float(v), 1) for v in np.exp(np.median(logs, axis=0))]
            row["bias_factor"] = [round(float(v), 2) for v in np.exp(np.median(logs - mean, axis=0))]
            excess = np.max(np.abs(logs - mean), axis=1)
            row["recall_range"] = {f"{tau:g}": round(float(np.mean(excess <= math.log(tau))), 3)
                                   for tau in TAUS}
            if entry[1] is not None:
                from category_priors.size_prior import mahalanobis2, weight_from_d2

                weights = [weight_from_d2(mahalanobis2(l, *entry)) for l in logs]
                row["recall_chi2"] = round(float(np.mean(np.asarray(weights) >= LABEL_THRESHOLD)), 3)
        if others:
            logs = np.log(np.maximum(np.asarray([o[key] for o in others]), 1e-4))
            excess = np.max(np.abs(logs - mean), axis=1)
            row["false_accept_range"] = {f"{tau:g}": round(float(np.mean(excess <= math.log(tau))), 3)
                                         for tau in TAUS}
        result["classes"][name] = row
    # size-only identification among the small classes present in the prior
    known = [name for name in small if name in priors.table]
    members = [o for o in objects if o["class"] in known]
    if members and len(known) > 1:
        means = np.asarray([priors.table[name][0] for name in known])
        logs = np.log(np.maximum(np.asarray([o[key] for o in members]), 1e-4))
        guess = np.argmin(np.linalg.norm(logs[:, None, :] - means[None], axis=2), axis=1)
        truth = np.asarray([known.index(o["class"]) for o in members])
        result["size_only_accuracy"] = round(float(np.mean(guess == truth)), 3)
        result["size_only_chance"] = round(float(np.max(np.bincount(truth)) / len(truth)), 3)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--prior", action="append", required=True, help="NAME=PATH")
    parser.add_argument("--classes", nargs="+", default=list(TEACHER_SMALL_CLASSES))
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-vertices", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.taxonomy import load_taxonomy

    names = [name.lower() for name in load_taxonomy().canonical_classes]
    objects = []
    for scene in args.scenes:
        found = collect_objects(scene, args.gt, args.saga_root, args.radius,
                                args.min_vertices, names)
        objects.extend(found)
        print(f"{scene}: {len(found)} GT objects", flush=True)
    small = tuple(name.lower() for name in args.classes)
    report = {"scenes": args.scenes, "objects": len(objects),
              "counts": {name: sum(o["class"] == name for o in objects) for name in small},
              "sources": {}}
    for spec in args.prior:
        label, path = spec.split("=", 1)
        priors = PriorTable(Path(path), small, "prior", 0, gate="range")
        report["sources"][label] = {domain: score_source(priors, objects, small, domain)
                                    for domain in ("gaussian", "vertex")}
    payload = {"report": report, "objects": objects}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
