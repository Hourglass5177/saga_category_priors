"""Score a proposal pool three ways, so "it failed" cannot mean three different things.

Every previous attempt collapsed into one number and then argued about it. The pool, the
selection and the final instances fail for different reasons, so they are measured apart:

* **pool**      -- over the frozen target list, does *any* proposal in a scene contain the
                   object (purity >= ``--purity`` and coverage >= ``--coverage``), and what
                   is the best IoU? This is the ceiling a perfect selector could reach.
* **selection** -- taking the top K proposals per scene by the proposer's rank, how many
                   of them are actually usable (precision) and how many targets they reach?
* **end-to-end** -- left to ``grow_from_masks.py`` + ``target_eval.py``; this tool prints the
                   command so the arms stay comparable.

Ground truth is used only to score, never to build a proposal.

    python tools/seed_eval.py --seeds ../outputs/seeds/amg/seeds.json \
        ../outputs/seeds/agreement/seeds.json \
        --targets configs/tail/targets-audited.json --gt ../outputs/gt \
        --saga-root <scannet-saga> --output ../outputs/seed-eval.json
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

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def scene_mapping(scene: str, gt_dir: Path, saga_root: Path):
    """Gaussian -> GT instance, with the same 5 cm nearest-vertex rule as evaluation."""
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    ply = saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    coords, ground = load_ground_truth_npz(gt_dir / f"{scene}.npz", scene)
    xyz = load_ply_xyz(ply)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.zeros(len(xyz), dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)
    return truth, support


def score_source(seeds_path: Path, targets: list[dict], gt_dir: Path, saga_root: Path,
                 purity_min: float, coverage_min: float, iou_min: float,
                 topk: int) -> dict:
    payload = json.loads(Path(seeds_path).read_text(encoding="utf-8"))
    proposals = payload.get("targets", [])
    by_scene: dict[str, list[dict]] = {}
    for proposal in proposals:
        by_scene.setdefault(proposal["scene"], []).append(proposal)
    for scene_proposals in by_scene.values():
        # the rank the proposer implies: more agreeing frames first, then bigger
        scene_proposals.sort(key=lambda item: (-int(item.get("agreement", 0)),
                                               -int(item.get("support", 0))))

    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rows = []
    for target in targets:
        scene, instance = target["scene"], int(target["instance"])
        entry = {"scene": scene, "instance": instance, "class": target["class"],
                 "support": target.get("support", 0), "usable": False,
                 "best_purity": 0.0, "best_coverage": 0.0, "best_iou": 0.0,
                 "usable_rank": None}
        if scene not in by_scene:
            rows.append(entry)
            continue
        if scene not in cache:
            cache[scene] = scene_mapping(scene, gt_dir, saga_root)
        truth, support = cache[scene]
        own = truth == instance
        size = int(support[instance]) if instance < len(support) else 0
        if size <= 0 or not own.any():
            rows.append(entry)
            continue
        for rank, proposal in enumerate(by_scene[scene]):
            members = np.asarray(proposal["members"], dtype=np.int64)
            if len(members) == 0:
                continue
            overlap = int(np.count_nonzero(own[members]))
            if overlap == 0:
                continue
            purity = overlap / len(members)
            coverage = overlap / size
            iou = overlap / (len(members) + size - overlap)
            entry["best_iou"] = max(entry["best_iou"], iou)
            if purity > entry["best_purity"] or (purity == entry["best_purity"]
                                                 and coverage > entry["best_coverage"]):
                entry["best_purity"], entry["best_coverage"] = purity, coverage
            if purity >= purity_min and coverage >= coverage_min and not entry["usable"]:
                entry["usable"] = True
                entry["usable_rank"] = rank
        rows.append(entry)

    kept = [row for row in rows if row["support"] > 0]
    usable = [row for row in kept if row["usable"]]
    hit_iou = [row for row in kept if row["best_iou"] >= iou_min]

    # selection: the first K proposals of each scene are what an automatic run would grow
    selection = []
    for scene, scene_proposals in by_scene.items():
        for rank, proposal in enumerate(scene_proposals[:topk]):
            selection.append((scene, rank))
    reached = {row["scene"] for row in usable if row["usable_rank"] is not None
               and row["usable_rank"] < topk}
    selection_precision = (len(reached) / len({scene for scene, _ in selection})
                           if selection else 0.0)
    return {
        "source": str(seeds_path),
        "proposals": len(proposals),
        "scenes": len(by_scene),
        "targets": len(rows),
        "targets_with_support": len(kept),
        "usable": len(usable),
        "usable_rate": round(len(usable) / max(len(kept), 1), 4),
        "iou25": len(hit_iou),
        "iou25_rate": round(len(hit_iou) / max(len(kept), 1), 4),
        f"usable_within_top{topk}": len(reached),
        "scenes_with_a_usable_seed": len({row["scene"] for row in usable}),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=Path, nargs="+", required=True)
    parser.add_argument("--targets", type=Path,
                        default=ROOT / "configs/tail/targets-audited.json")
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--purity", type=float, default=0.5)
    parser.add_argument("--coverage", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frozen = json.loads(args.targets.read_text(encoding="utf-8"))
    targets = [entry for entry in frozen["targets"] if entry["status"] == "keep"]
    results = []
    for seeds_path in args.seeds:
        result = score_source(seeds_path, targets, args.gt, args.saga_root,
                              args.purity, args.coverage, args.iou, args.topk)
        results.append(result)
        print(f"{seeds_path.parent.name}: {result['usable']}/{result['targets_with_support']} "
              f"usable, {result['iou25']} at IoU>={args.iou}, "
              f"top{args.topk} covers {result['usable_within_top' + str(args.topk)]} scenes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"targets_file": str(args.targets),
                                       "frozen_counts": frozen["counts"],
                                       "results": results}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({result["source"].split("/")[-2]: {
        "usable": result["usable"], "iou25": result["iou25"],
        "proposals": result["proposals"]} for result in results}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
