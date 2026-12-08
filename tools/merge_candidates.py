"""Add 2D-vote small-object candidates to finished predictions (CPU, offline).

Input: prediction directories (``<pred>/<scene>/output.json``, normally the export-fixed
replay of ``tools/refinalize.py``) and candidate files written by
``tools/gvote_components.py --write-candidates`` (members, class, mean vote, observed share,
size-prior verdict). For each scene the candidates kept by ``--gate`` are, in descending
score order,

* dropped if they duplicate an exported instance (Gaussian-domain IoU >= ``--dedup-iou``);
* given their Gaussians: ``--take background`` only unlabelled ones; ``--take host`` also
  Gaussians of exported instances whose class is not in the candidate channel (a book may
  take points from the table it lies on, not from another small object);
* dropped if fewer than ``--min-points`` Gaussians remain;
* scored by ``--score`` (s1 mean vote, s2 x prior typicality, s3 x observed share) and
  either appended below every existing instance (``--rank append``: score mapped to
  [0.05, 0.2), existing instances score >= 0.2 after the export fix) or ranked with them
  (``--rank mixed``).

``--gate``: ``prior`` keeps candidates the candidate file's prior accepted; ``none`` keeps
all. Controls (shuffled / class-agnostic priors) are separate candidate files.

    python tools/merge_candidates.py --predictions <refin> --candidates <cand> \
        --saga-root <root> --scenes s.json --output-root <out> --take background \
        --score s1 --rank append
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
APPEND_LOW, APPEND_HIGH = 0.05, 0.2


def merge_scene(output: dict, xyz: np.ndarray, candidates: list[dict], *, gate: str,
                take: str, score_rule: str, rank: str, dedup_iou: float, min_points: int,
                channel: set[str]) -> tuple[dict, list[dict]]:
    from category_priors.gvote import candidate_score
    from category_priors.prediction_contract import normalize_prediction
    from category_priors.prediction_finalization import oriented_bbox_by_raw

    labels = np.asarray(output["point_labels"], dtype=np.int64).copy()
    instances = {int(k): dict(v) for k, v in output["instances"].items()}
    is_big = np.asarray(output["is_big_gaussian"], dtype=bool)
    owners_all, counts_all = np.unique(labels[labels >= 0], return_counts=True)
    sizes = {int(k): int(v) for k, v in zip(owners_all, counts_all)}
    protected = {key for key, meta in instances.items()
                 if str(meta.get("class", "")).lower() in channel}

    pool = [c for c in candidates if gate == "none" or c["prior_keep"]]
    for c in pool:
        c["score_raw"] = candidate_score(c, score_rule)
    pool.sort(key=lambda c: -c["score_raw"])
    next_id = max(instances, default=-1) + 1
    records, added = [], {}
    for c in pool:
        members = c["members"]
        current = labels[members]
        record = {"class": c["class"], "support": int(len(members)),
                  "score_raw": round(c["score_raw"], 4)}
        owners, counts = np.unique(current[current >= 0], return_counts=True)
        duplicate = False
        for owner, inter in zip(owners, counts):
            union = len(members) + sizes.get(int(owner), 0) - int(inter)
            if inter / union >= dedup_iou:
                duplicate = True
                break
        if duplicate:
            record["result"] = "duplicate"
            records.append(record)
            continue
        if take == "background":
            free = current == -1
        else:
            blocked = np.asarray(sorted(protected | set(added)), dtype=np.int64)
            free = (current == -1) | ((current >= 0) & ~np.isin(current, blocked))
        chosen = members[free]
        if len(chosen) < min_points:
            record["result"] = "too_few"
            records.append(record)
            continue
        previous = labels[chosen]
        for owner, lost in zip(*np.unique(previous[previous >= 0], return_counts=True)):
            sizes[int(owner)] -= int(lost)
        labels[chosen] = next_id
        sizes[next_id] = int(len(chosen))
        score = c["score_raw"] if rank == "mixed" else \
            APPEND_LOW + (APPEND_HIGH - APPEND_LOW) * min(max(c["score_raw"], 0.0), 0.999999)
        added[next_id] = {"class": c["class"], "score": float(score)}
        record.update({"result": "added", "points": int(len(chosen)), "id": next_id})
        records.append(record)
        next_id += 1

    if added:
        bbox = oriented_bbox_by_raw(labels, xyz, is_big)
        for key, meta in added.items():
            meta["bbox"] = list(bbox[key])
            instances[key] = meta
    # an instance that lost all its points to candidates disappears in normalisation
    contracted = normalize_prediction(labels, {str(k): v for k, v in instances.items()})
    merged = {"point_labels": contracted.point_labels.tolist(),
              "is_big_gaussian": output["is_big_gaussian"],
              "is_transparent_gaissian": output["is_transparent_gaissian"],
              "instances": contracted.instances,
              "prediction_contract": contracted.audit}
    return merged, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gate", choices=("prior", "none"), default="prior")
    parser.add_argument("--take", choices=("background", "host"), default="background")
    parser.add_argument("--score", choices=("s1", "s2", "s3"), default="s1")
    parser.add_argument("--rank", choices=("append", "mixed"), default="append")
    parser.add_argument("--dedup-iou", type=float, default=0.5)
    parser.add_argument("--min-points", type=int, default=10)
    parser.add_argument("--channel", nargs="+", default=None,
                        help="small-object channel classes (protected from --take host); "
                             "default: the classes present in the candidate files")
    args = parser.parse_args()

    from category_priors.evaluator import load_ply_xyz
    from category_priors.gvote import load_candidates

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    loaded = {scene: load_candidates(args.candidates / f"{scene}.npz") for scene in scenes
              if (args.candidates / f"{scene}.npz").is_file()}
    channel = set(args.channel) if args.channel else {c["class"] for cs in loaded.values() for c in cs}
    summary = {"options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "channel": sorted(channel), "scenes": {}}
    for scene in scenes:
        output = json.loads((args.predictions / scene / "output.json").read_text(encoding="utf-8"))
        candidates = loaded.get(scene, [])
        if candidates:
            xyz = load_ply_xyz(args.saga_root / scene / PLY).astype(np.float32)
            output, records = merge_scene(
                output, xyz, candidates, gate=args.gate, take=args.take, score_rule=args.score,
                rank=args.rank, dedup_iou=args.dedup_iou, min_points=args.min_points,
                channel=channel)
        else:
            records = []
        target = args.output_root / scene / "output.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(output), encoding="utf-8")
        from collections import Counter
        outcome = dict(Counter(r["result"] for r in records))
        summary["scenes"][scene] = {"instances": len(output["instances"]), "outcome": outcome,
                                    "records": records}
        print(f"{scene}: {outcome}", flush=True)
    (args.output_root / "merge_summary.json").write_text(json.dumps(summary, indent=1),
                                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
