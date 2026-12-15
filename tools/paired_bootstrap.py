"""Paired scene bootstrap of the small-object AP difference between two arms.

Both arms are scored on the same resampled scene lists (``tail_ap.bootstrap``'s scheme), so
the interval is for "method - baseline" itself, not two overlapping per-arm intervals. A
lower bound above 0 is what the stage 5 plan calls a significant gain.

    python tools/paired_bootstrap.py --base <dir> --method <dir> --gt <gt> --saga-root <root> \
        --scenes holdout.json --rounds 200 --output diff.json [--min-mapped 0.85]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-mapped", type=float, default=0.90)
    parser.add_argument("--min-region-size", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.evaluator import HISTORICAL_10_OVERLAPS, evaluate_instances
    from category_priors.taxonomy import load_taxonomy
    from tools.tail_ap import load

    classes = load_taxonomy().canonical_classes
    small = load_evaluation_strata(ROOT / "category_priors/evaluation_strata.json").small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    arms = {}
    for name, root in (("base", args.base), ("method", args.method)):
        gt, pred, missing = load(args.gt, root, args.saga_root, scenes, 0.05, args.min_mapped)
        if missing:
            raise SystemExit(f"{name}: missing scenes {missing}")
        arms[name] = (gt, pred)
    gt = arms["base"][0]
    by_scene = {name: {} for name in arms}
    for name, (_, pred) in arms.items():
        for p in pred:
            by_scene[name].setdefault(p.scene_id, []).append(p)

    def score(stratum, picks):
        out = {}
        for name in arms:
            sampled_gt, sampled_pred = [], []
            for repeat, index in enumerate(picks):
                scene = gt[int(index)]
                tag = f"{scene.scene_id}#{repeat}"
                sampled_gt.append(dataclasses.replace(scene, scene_id=tag))
                sampled_pred += [dataclasses.replace(p, scene_id=tag) for p in by_scene[name].get(scene.scene_id, [])]
            result = evaluate_instances(sampled_gt, sampled_pred, classes, overlaps=HISTORICAL_10_OVERLAPS,
                                        min_region_size=args.min_region_size, size_range=stratum)
            out[name] = result["aggregate"].get(result["primary_metric"])
        return out

    report = {"base": str(args.base), "method": str(args.method), "scenes": str(args.scenes), "rounds": args.rounds}
    rng = np.random.default_rng(args.seed)
    rounds = [rng.integers(0, len(gt), size=len(gt)) for _ in range(args.rounds)]
    for key, stratum in (("small", (0.0, small)), ("not_small", (small, float("inf")))):
        point = score(stratum, np.arange(len(gt)))
        diffs = []
        for picks in rounds:
            s = score(stratum, picks)
            if s["base"] is not None and s["method"] is not None:
                diffs.append(s["method"] - s["base"])
        diffs = np.array(diffs)
        report[key] = {"base": point["base"], "method": point["method"],
                       "diff": None if point["base"] is None else point["method"] - point["base"],
                       "diff_low": float(np.percentile(diffs, 2.5)), "diff_high": float(np.percentile(diffs, 97.5)),
                       "share_positive": float((diffs > 0).mean()), "rounds_used": int(len(diffs))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
