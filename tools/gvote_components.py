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


def spread_votes(xyz, ids, seen, hits, count, min_seen, propagate, k, radius):
    """Per-Gaussian vote ratio (count x classes); unobserved rows NaN unless propagated."""
    from scipy.spatial import cKDTree

    ratio = np.full((count, hits.shape[1]), np.nan, dtype=np.float32)
    observed = seen >= min_seen
    obs_ids = ids[observed]
    ratio[obs_ids] = hits[observed] / seen[observed][:, None]
    if propagate == "knn" and len(obs_ids):
        missing = np.setdiff1d(np.arange(count), obs_ids, assume_unique=False)
        tree = cKDTree(xyz[obs_ids])
        distance, nearest = tree.query(xyz[missing], k=k, distance_upper_bound=radius, workers=-1)
        if k == 1:
            distance, nearest = distance[:, None], nearest[:, None]
        observed_ratio = ratio[obs_ids]
        for start in range(0, len(missing), 200000):
            part = slice(start, start + 200000)
            valid = np.isfinite(distance[part])
            has = valid.any(axis=1)
            safe = np.where(valid, nearest[part], 0)
            gathered = observed_ratio[safe]  # rows x k x classes
            gathered[~valid] = 0.0
            mean = gathered.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)[:, None]
            ratio[missing[part][has]] = mean[has]
    return ratio


def components_for_class(xyz, selected, cc_radius, min_component):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if len(selected) < min_component:
        return []
    pairs = cKDTree(xyz[selected]).query_pairs(cc_radius, output_type="ndarray")
    n = len(selected)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) \
        if len(pairs) else coo_matrix((n, n))
    _, comp = connected_components(graph, directed=False)
    order = np.argsort(comp, kind="stable")
    bounds = np.flatnonzero(np.diff(comp[order])) + 1
    groups = np.split(selected[order], bounds)
    return [g for g in groups if len(g) >= min_component]


def analyse_scene(scene, args, saga20, small_diag, priors):
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal
    from category_priors.size_prior import robust_extents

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

    best_small = {}
    candidates = []
    classes = sorted(set(args.classes) | ({o["class"] for o in objects if o["small"]}
                                          if args.all_small_classes else set()))
    for name in classes:
        ci = saga20.index(name)
        column = ratio[:, ci]
        selected = np.flatnonzero(np.nan_to_num(column, nan=0.0) >= args.vote_min)
        if len(selected) > args.max_selected:
            continue
        same_class = [(j, o) for j, o in enumerate(objects) if o["class"] == name]
        for members in components_for_class(xyz, selected, args.cc_radius, args.min_component):
            extents = robust_extents(xyz[members].astype(np.float64))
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
                      "extents_m": [round(float(v), 4) for v in extents],
                      "best_iou": round(best, 4), "best_small": best_is_small,
                      "best_gt": best_gt}
            if priors is not None and name in priors.table:
                weight, excess = priors.weight(name, extents)
                record["prior_keep"] = bool(weight >= 0.5)
                record["prior_excess"] = None if excess is None else round(float(excess), 3)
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
    parser.add_argument("--classes", nargs="+", default=["book", "cup", "phone", "socket", "switch"])
    parser.add_argument("--all-small-classes", action="store_true",
                        help="also form candidates for every class that has a small GT object")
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
