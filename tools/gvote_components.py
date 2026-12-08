"""Form class-specific 3D candidates from per-Gaussian 2D class votes (CPU, offline).

Input: the per-scene vote arrays written by ``tools/mask_lift_probe.py --save-votes``
(for every Gaussian that was the strongest contributor of at least one pixel: how many
such pixels, and how many of them lay inside a mask of each SAGA20 class).

Most Gaussians of a small object are never the strongest contributor of a pixel, so the
votes are first spread to them (``--propagate knn``: an unobserved Gaussian takes the mean
vote of its ``--k`` nearest observed Gaussians within ``--radius``). Gaussians whose vote
for class c is >= ``--vote-min`` are grouped into 3D connected components
(``--cc-radius``); each component of >= ``--min-component`` Gaussians is a candidate of
class c. Candidates are matched to GT objects in the evaluator's vertex domain (GT vertex
-> nearest Gaussian within 5 cm), and optionally judged by a class size prior
(``--prior-path``, range gate ``--tau``; ``--prior-mode shuffle/agnostic`` controls).

Reported per configuration:
  recall_small@0.25/0.5   small GT objects with a same-class candidate at vertex IoU >= t
  candidates / matched    candidates of the voted classes, and those matching any GT of
                          their class at IoU >= 0.25 (large or small)
  after the prior gate    the same counts for candidates the size prior accepts

    python tools/gvote_components.py --votes <dir> --gt <gt> --saga-root <root> \
        --scenes s.json --propagate knn --prior-path <prior.json> --output out.json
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

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


from category_priors.gvote import (GvoteParams, build_candidates,  # noqa: E402
                                   full_seen, save_candidates, small_channel_classes,
                                   spread_votes)


def analyse_scene(scene, args, saga20, small_diag, priors):
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal
    votes = np.load(args.votes / f"{scene}.npz")
    xyz = load_ply_xyz(args.saga_root / scene / PLY)
    count = int(votes["count"])
    assert count == len(xyz), f"{scene}: vote arrays do not match the PLY"
    ratio = spread_votes(xyz, votes["ids"], votes["seen"], votes["hits"], count,
                         args.min_seen, args.propagate, args.k, args.radius)
    coords, gt = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
    distance, nearest = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance) & (nearest < count)
    vertex_gaussian = np.where(mapped, nearest, -1)

    objects = []
    for class_id, name in enumerate(saga20):
        class_mask = gt.semantic == class_id
        for instance_id in np.unique(gt.instance[class_mask]):
            if instance_id < 0:
                continue
            mask = class_mask & (gt.instance == instance_id)
            if int(mask.sum()) < args.min_vertices:
                continue
            objects.append({"class": name, "mask": mask, "gt_instance": int(instance_id),
                            "small": obb_diagonal(coords[mask]) <= small_diag})

    def vertex_iou(members: np.ndarray, gt_mask: np.ndarray) -> float:
        in_component = np.zeros(count, dtype=bool)
        in_component[members] = True
        predicted = mapped & in_component[np.maximum(vertex_gaussian, 0)]
        inter = np.count_nonzero(predicted & gt_mask)
        union = np.count_nonzero(predicted | gt_mask)
        return inter / union if union else 0.0

    params = GvoteParams(min_seen=args.min_seen, propagate=args.propagate, k=args.k,
                         radius=args.radius, vote_min=args.vote_min, cc_radius=args.cc_radius,
                         min_component=args.min_component, max_selected=args.max_selected)
    seen_all = full_seen(votes["ids"], votes["seen"], count)
    channel = sorted(set(args.classes) | ({o["class"] for o in objects if o["small"]}
                                          if args.all_small_classes else set()))
    built = build_candidates(xyz, ratio, seen_all, channel, saga20, params, priors)
    if args.write_candidates is not None:
        args.write_candidates.mkdir(parents=True, exist_ok=True)
        save_candidates(args.write_candidates / f"{scene}.npz", built)
    best_small = {}
    candidates = []
    for built_record in built:
        name, members = built_record["class"], built_record["members"]
        same_class = [(j, o) for j, o in enumerate(objects) if o["class"] == name]
        best, best_is_small, best_gt = 0.0, False, None
        # only GT objects that share Gaussians with the component can overlap it
        touched = np.zeros(count, dtype=bool)
        touched[members] = True
        for j, o in same_class:
            g = vertex_gaussian[o["mask"] & mapped]
            if not touched[g].any():
                continue
            iou = vertex_iou(members, o["mask"])
            if o["small"]:
                best_small[j] = max(best_small.get(j, 0.0), iou)
            if iou > best:
                best, best_is_small, best_gt = iou, o["small"], o["gt_instance"]
        record = {"class": name, "support": int(len(members)),
                  "extents_m": [round(float(v), 4) for v in built_record["extents_m"]],
                  "mean_vote": round(built_record["mean_vote"], 4),
                  "observed_frac": round(built_record["observed_frac"], 4),
                  "best_iou": round(best, 4), "best_small": best_is_small,
                  "best_gt": best_gt}
        if priors is not None:
            record["prior_keep"] = built_record["prior_keep"]
            excess = built_record["prior_excess"]
            record["prior_excess"] = None if excess is None else round(excess, 3)
        candidates.append(record)
    small_records = [{"class": o["class"], "gt_instance": o["gt_instance"],
                      "iou": round(best_small.get(j, 0.0), 4)}
                     for j, o in enumerate(objects) if o["small"]]
    return small_records, candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--votes", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", default=None,
                        help="candidate classes; default: the prior-defined small-object "
                             "channel (prior mean OBB diagonal <= the small threshold)")
    parser.add_argument("--channel-prior", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"),
                        help="true prior that defines the channel (kept fixed in controls)")
    parser.add_argument("--all-small-classes", action="store_true",
                        help="DIAGNOSTIC ONLY (reads GT): also form candidates for every "
                             "class that has a small GT object in the scene")
    parser.add_argument("--write-candidates", type=Path, default=None,
                        help="directory for per-scene candidate npz (members, scores, prior)")
    parser.add_argument("--propagate", choices=("none", "knn"), default="knn")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-seen", type=int, default=3)
    parser.add_argument("--vote-min", type=float, default=0.5)
    parser.add_argument("--cc-radius", type=float, default=0.03)
    parser.add_argument("--min-component", type=int, default=10)
    parser.add_argument("--max-selected", type=int, default=400000)
    parser.add_argument("--min-vertices", type=int, default=100)
    parser.add_argument("--prior-path", type=Path, default=None)
    parser.add_argument("--prior-mode", choices=("prior", "shuffle", "agnostic"), default="prior")
    parser.add_argument("--prior-seed", type=int, default=0)
    parser.add_argument("--tau", type=float, default=3.0)
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.size_prior import PriorTable
    from category_priors.taxonomy import load_taxonomy

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    small_diag = load_evaluation_strata().small_diagonal_threshold_m
    priors = None
    if args.prior_path is not None:
        priors = PriorTable(args.prior_path, tuple(saga20), args.prior_mode, args.prior_seed,
                            gate="range", tau=args.tau)
    if args.classes is None:
        channel_priors = PriorTable(args.channel_prior, tuple(saga20), "prior", 0,
                                    gate="range", tau=args.tau)
        args.classes = small_channel_classes(channel_priors, saga20, small_diag)
    print(f"candidate channel: {args.classes}", flush=True)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    smalls, candidates = [], []
    for scene in scenes:
        if not (args.votes / f"{scene}.npz").is_file():
            continue
        small_records, scene_candidates = analyse_scene(scene, args, saga20, small_diag, priors)
        for record in small_records + scene_candidates:
            record["scene"] = scene
        smalls.extend(small_records)
        candidates.extend(scene_candidates)
        print(f"{scene}: {len(small_records)} small GT, {len(scene_candidates)} candidates",
              flush=True)
    voted = set(args.classes)
    in_scope = [r for r in smalls if r["class"] in voted or args.all_small_classes]

    def counts(rows):
        return {"candidates": len(rows),
                "matched_any_gt@0.25": sum(r["best_iou"] >= 0.25 for r in rows),
                "matched_small_gt@0.25": sum(r["best_iou"] >= 0.25 and r["best_small"] for r in rows)}

    summary = {
        "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "small_gt_in_scope": len(in_scope),
        "recall_small@0.25": sum(r["iou"] >= 0.25 for r in in_scope),
        "recall_small@0.5": sum(r["iou"] >= 0.5 for r in in_scope),
        "all_candidates": counts(candidates),
        "pairing": getattr(priors, "pairing", None),
    }
    if priors is not None:
        judged = [r for r in candidates if "prior_keep" in r]
        summary["prior_kept"] = counts([r for r in judged if r["prior_keep"]])
        summary["prior_dropped"] = counts([r for r in judged if not r["prior_keep"]])
    by_class = {}
    for name in sorted({r["class"] for r in in_scope}):
        rows = [r for r in in_scope if r["class"] == name]
        by_class[name] = {"n": len(rows), "recall@0.25": sum(r["iou"] >= 0.25 for r in rows)}
    summary["by_class"] = by_class
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "small": smalls,
                                       "candidates": candidates}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
