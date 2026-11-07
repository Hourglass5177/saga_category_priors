"""Turn automatic 2-D proposals into seed candidates, with prompt points and a class guess.

Everything downstream so far started from a ground-truth instance: ``run_samv_probe.py``
reads its prompts out of a GT coverage file, and ``grow_from_masks.py`` takes a
``class_name`` column that only a GT-based inventory could fill. That is why the only
honest number we have for "size prior + growth" (11/25) is an upper bound.

This tool produces the missing front half. It consumes proposals that already exist
(SAM's automatic masks lifted by ``render_mask_members.py``) and emits three artifacts:

* ``seeds.json``    -- one record per proposal: 3-D members, agreement core, class guess;
* ``coverage.json`` -- the row format ``grow_from_masks.py`` already reads;
* ``bundles/``      -- ``<scene>__<id>.npz`` mask bundles, same reader as well.

Two sources are offered. ``amg`` treats every lifted mask as its own proposal, which is
the pool the rest of the project has been scoring. ``agreement`` merges lifts whose 3-D
membership agrees across *different frames*: re-observation is the only feature that ever
measured above chance for tail targets (AUC 0.626), but it was only ever used to rank
candidates, never to build a better one.

Prompt points reuse ``tools/fps_prompt.region_prompts``: the teacher's correction was that
the single highest-contribution pixel lands on whatever is most prominent inside a mask,
so pixels are filtered by contribution and then spread with farthest-point sampling. They
are stored for the prompt-driven source (SAM-V); the AMG/agreement path does not need them.

    python tools/seed_proposer.py --source agreement --scenes ../scenes_small.json \
        --candidates ../amg3d_v2 --amg-masks ../amg_masks \
        --saga-root <scannet-saga> --priors configs/baseline/metric-priors-train-v2.json \
        --output ../outputs/seeds/agreement --emit-bundles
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

TARGET_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")
ALIAS = {"socket": "power outlet", "switch": "light switch", "phone": "telephone"}
DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def prior_diagonals(path: Path) -> dict[str, float]:
    """Class name -> typical diagonal, skipping classes the prior never measured."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = [str(name).lower() for name in payload["class_names"]]
    table = {}
    for position, name in enumerate(names):
        if not bool(payload["valid"][position]):
            continue
        table[name] = float(np.linalg.norm(np.exp(payload["log_dimensions_mean"][position])))
    return table


def pca_extents(points: np.ndarray) -> np.ndarray:
    """Principal-axis extents, longest first -- the frame the size priors live in."""
    if len(points) < 3:
        return np.zeros(3)
    centred = points - points.mean(axis=0)
    axes = np.linalg.svd(centred, full_matrices=False)[2]
    projected = centred @ axes.T
    return np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]


def guess_class(dimensions: np.ndarray, priors, diagonals: dict[str, float]) -> tuple[str, str, float]:
    """Most likely target class from the metric extent alone.

    Geometry only. The calibrated fusion needs the semantic features and adds a second
    moving part, so this records the plain size likelihood and the gap to the runner-up;
    callers can stratify on that gap when the guess is weak.
    """
    from category_priors.class_posterior import gaussian_logpdf

    usable = [(name, diagonals[ALIAS.get(name, name)]) for name in TARGET_CLASSES
              if ALIAS.get(name, name) in diagonals]
    if not usable:
        return "object", "object", 0.0
    log_dims = np.log(np.maximum(dimensions, 1e-4))
    scores = gaussian_logpdf(log_dims, priors.mean, priors.covariance)
    names = [str(name).lower() for name in priors.names]
    ranked = sorted(((float(scores[names.index(ALIAS.get(name, name))]), name)
                     for name, _ in usable), reverse=True)
    best_score, best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else ranked[0]
    return best, second[1], round(best_score - second[0], 3)


def agreement_groups(members: list[np.ndarray], frames: list[str],
                     jaccard: float) -> list[list[int]]:
    """Group lifts describing the same region when they come from different frames.

    The inverted index is the one ``seed_selector`` already builds to count
    re-observations; here the shared count becomes a Jaccard ratio and merges instead of
    only scoring. Two lifts from the *same* frame never confirm each other: a duplicate
    mask on one view is a duplicate, not evidence.
    """
    inverted: dict[int, list[int]] = defaultdict(list)
    for position, entry in enumerate(members):
        for member in entry:
            inverted[int(member)].append(position)

    parent = list(range(len(members)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    for position, entry in enumerate(members):
        shared: dict[int, int] = defaultdict(int)
        for member in entry:
            for other in inverted[int(member)]:
                if other != position:
                    shared[other] += 1
        for other, count in shared.items():
            if other <= position:
                continue
            if frames[position] and frames[position] == frames[other]:
                continue
            union_size = len(entry) + len(members[other]) - count
            if union_size > 0 and count / union_size >= jaccard:
                union(position, other)

    groups: dict[int, list[int]] = defaultdict(list)
    for position in range(len(members)):
        groups[find(position)].append(position)
    return [sorted(group) for _, group in sorted(groups.items())]


def build_scene(scene: str, candidates_dir: Path, xyz: np.ndarray, priors,
                diagonals: dict[str, float], source: str, jaccard: float,
                min_support: int, max_support: int) -> tuple[list[dict], dict]:
    payload = json.loads((candidates_dir / f"{scene}.json").read_text(encoding="utf-8"))
    entries = payload.get("candidates", [])
    frame_of = [str(entry.get("frame", "")) for entry in entries]
    members = [np.asarray(entry.get("members", []), dtype=np.int64) for entry in entries]

    keep = [position for position, entry in enumerate(entries)
            if min_support <= len(members[position]) <= max_support]
    if not keep:
        return [], {"scene": scene, "candidates": len(entries), "kept": 0, "proposals": 0}

    kept_members = [members[position] for position in keep]
    kept_frames = [frame_of[position] for position in keep]
    if source == "agreement":
        groups = agreement_groups(kept_members, kept_frames, jaccard)
    else:
        groups = [[position] for position in range(len(keep))]

    proposals = []
    for group in groups:
        union = np.unique(np.concatenate([kept_members[position] for position in group]))
        if len(group) == 1:
            core = kept_members[group[0]]
        else:
            counts: dict[int, int] = defaultdict(int)
            for position in group:
                for member in kept_members[position]:
                    counts[int(member)] += 1
            need = max(2, int(np.ceil(len(group) / 2)))
            core = np.asarray([member for member, count in counts.items() if count >= need],
                              dtype=np.int64)
            if len(core) < 5:
                core = union
        dims = pca_extents(xyz[union])
        class_name, second, gap = guess_class(dims, priors, diagonals)
        proposals.append({
            "id": len(proposals),
            "scene": scene,
            "members": [int(value) for value in union],
            "core": [int(value) for value in core],
            "mask_refs": [{"frame": frame_of[keep[position]],
                           "mask": int(entries[keep[position]].get("mask", -1)),
                           "area": float(entries[keep[position]].get("area", 0.0))}
                          for position in group],
            "frames": sorted({frame_of[keep[position]] for position in group
                              if frame_of[keep[position]]}),
            "agreement": len({frame_of[keep[position]] for position in group
                              if frame_of[keep[position]]}),
            "extent": round(float(dims[0]), 4),
            "class_name": class_name,
            "class_second": second,
            "class_gap": gap,
            "support": int(len(union)),
        })
    return proposals, {"scene": scene, "candidates": len(entries), "kept": len(keep),
                       "proposals": len(proposals)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("amg", "agreement"), required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True,
                        help="directory of lifted masks, one <scene>.json per scene")
    parser.add_argument("--amg-masks", type=Path, default=None,
                        help="per-frame mask tensors; required with --emit-bundles")
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--max-support", type=int, default=8000)
    parser.add_argument("--jaccard", type=float, default=0.5)
    parser.add_argument("--max-proposals", type=int, default=0,
                        help="keep only the top N proposals per scene (0 = all)")
    parser.add_argument("--emit-bundles", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.class_posterior import load_fusion_priors
    from category_priors.evaluator import load_ply_xyz

    priors = load_fusion_priors(args.priors)
    diagonals = prior_diagonals(args.priors)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)

    all_proposals, summary, coverage = [], [], []
    for scene in scenes:
        candidate_path = args.candidates / f"{scene}.json"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (candidate_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        proposals, stat = build_scene(scene, args.candidates, xyz, priors, diagonals,
                                      args.source, args.jaccard, args.min_support, args.max_support)
        if args.max_proposals and len(proposals) > args.max_proposals:
            proposals.sort(key=lambda item: (-item["agreement"], -item["support"]))
            proposals = proposals[: args.max_proposals]
            for position, proposal in enumerate(proposals):
                proposal["id"] = position
        for proposal in proposals:
            coverage.append({"scene": scene, "instance": proposal["id"],
                             "class_name": proposal["class_name"],
                             "support": proposal["support"], "source": args.source,
                             "agreement": proposal["agreement"],
                             "class_gap": proposal["class_gap"]})
        summary.append(stat)
        all_proposals.extend(proposals)
        print(f"{scene}: {stat['candidates']} lifts -> {len(proposals)} proposals", flush=True)

    (args.output / "seeds.json").write_text(
        json.dumps({"source": args.source, "scenes": len(summary),
                    "proposals": len(all_proposals), "summary": summary,
                    "targets": all_proposals}, ensure_ascii=False), encoding="utf-8")
    (args.output / "coverage.json").write_text(
        json.dumps({"rows": coverage}, ensure_ascii=False), encoding="utf-8")

    if args.emit_bundles:
        if args.amg_masks is None:
            raise SystemExit("--emit-bundles needs --amg-masks")
        from tools.seed_bundles import write_bundles

        written = write_bundles(args.output / "seeds.json", args.amg_masks,
                                args.output / "bundles")
        print(json.dumps({"bundles": written}))
    print(json.dumps({"source": args.source, "scenes": len(summary),
                      "proposals": len(all_proposals)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
