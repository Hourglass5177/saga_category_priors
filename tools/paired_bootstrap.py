"""Paired scene bootstrap of the small-object AP difference between a method and its controls.

Every arm is scored on the same resampled scene lists, so the interval is for "method - control"
itself, not two overlapping per-arm intervals. A lower bound above 0 means a significant gain.

Matching (mask intersections, box diagonals) is done once per scene, class and arm; a resampled
round only re-runs the ScanNet AP loop on cached per-scene matches, so 200 rounds cost about as
much as one evaluation. The full-set number equals ``tools/eval_protocol.py``.

    python tools/paired_bootstrap.py --method <dir> --base <dir> [--control name=<dir> ...] \
        --gt <gt> --saga-root <root> --scenes scenes.json --rounds 200 --output diff.json [--min-mapped 0.85]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare(gt, predictions, n_classes, stratum, min_region):
    """cache[class][scene] = (prepared tuple, valid GT count, has prediction)."""
    from category_priors.evaluator import _prepare_class_matches

    valid = np.arange(n_classes, dtype=np.int64)
    by = {}
    for index, p in enumerate(predictions):
        if 0 <= p.class_id < n_classes:
            by.setdefault((p.class_id, p.scene_id), []).append((index, p))
    cache = []
    for class_id in range(n_classes):
        per_scene = {}
        for scene in gt:
            preds = by.get((class_id, scene.scene_id), [])
            prepared, total, has = _prepare_class_matches(
                [scene], {scene.scene_id: preds}, class_id, min_region, valid, stratum)
            per_scene[scene.scene_id] = (prepared[scene.scene_id], total, has)
        cache.append(per_scene)
    return cache


def score(cache, scene_ids, picks, overlaps, min_region):
    """Primary metric (mean over thresholds of the class-mean AP) on a resampled scene list."""
    from category_priors.evaluator import _evaluate_class_at_overlap

    per_threshold = {t: [] for t in overlaps}
    for per_scene in cache:
        prepared, total, has, scenes = {}, 0, False, []
        for repeat, index in enumerate(picks):
            sid = scene_ids[int(index)]
            tag = f"{sid}#{repeat}"
            (all_gt, counts, preds, ignored), t, h = per_scene[sid]
            prepared[tag] = (all_gt, counts, [((tag, e[0]),) + tuple(e[1:]) for e in preds], ignored)
            total += t
            has = has or h
            scenes.append(SimpleNamespace(scene_id=tag))
        for t in overlaps:
            ap = _evaluate_class_at_overlap(scenes, prepared, total, has, t, min_region)
            if ap is not None:
                per_threshold[t].append(ap)
    means = [float(np.mean(v)) for v in per_threshold.values() if v]
    return float(np.mean(means)) if means else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--control", action="append", default=[], metavar="NAME=DIR",
                        help="extra arms compared against the method on the same rounds")
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--base-saga-root", type=Path, default=None,
                        help="基线组用另一套高斯时给出（例如换了取帧重建的场景）；默认同 --saga-root")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-mapped", type=float, default=0.90)
    parser.add_argument("--min-region-size", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.evaluator import HISTORICAL_10_OVERLAPS
    from category_priors.taxonomy import load_taxonomy
    from tools.tail_ap import load

    classes = load_taxonomy().canonical_classes
    small = load_evaluation_strata(ROOT / "category_priors/evaluation_strata.json").small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    arms = {"method": args.method, "base": args.base}
    for item in args.control:
        name, path = item.split("=", 1)
        arms[name] = Path(path)

    gt, loaded = None, {}
    for name, root in arms.items():
        saga_root = args.base_saga_root if (name == "base" and args.base_saga_root) else args.saga_root
        g, pred, missing = load(args.gt, root, saga_root, scenes, 0.05, args.min_mapped)
        if missing:
            raise SystemExit(f"{name}: missing scenes {missing}")
        gt = gt or g
        loaded[name] = pred
        print("loaded", name, len(pred), flush=True)
    scene_ids = [s.scene_id for s in gt]
    rng = np.random.default_rng(args.seed)
    rounds = [rng.integers(0, len(gt), size=len(gt)) for _ in range(args.rounds)]
    overlaps = tuple(float(v) for v in HISTORICAL_10_OVERLAPS)

    report = {"arms": {k: str(v) for k, v in arms.items()}, "scenes": str(args.scenes),
              "saga_root": str(args.saga_root), "base_saga_root": str(args.base_saga_root or args.saga_root),
              "n_scenes": len(gt), "rounds": args.rounds}
    for key, stratum in (("small", (0.0, small)), ("not_small", (small, float("inf")))):
        caches = {name: prepare(gt, pred, len(classes), stratum, args.min_region_size)
                  for name, pred in loaded.items()}
        point = {name: score(c, scene_ids, np.arange(len(gt)), overlaps, args.min_region_size)
                 for name, c in caches.items()}
        samples = {name: [score(c, scene_ids, picks, overlaps, args.min_region_size) for picks in rounds]
                   for name, c in caches.items()}
        block = {"point": point}
        for name in arms:
            if name == "method":
                continue
            diffs = np.array([m - b for m, b in zip(samples["method"], samples[name])
                              if m is not None and b is not None])
            block[f"method-{name}"] = {
                "diff": None if point[name] is None else point["method"] - point[name],
                "diff_low": float(np.percentile(diffs, 2.5)), "diff_high": float(np.percentile(diffs, 97.5)),
                "share_positive": float((diffs > 0).mean()), "rounds_used": int(len(diffs))}
        report[key] = block
        print(key, json.dumps(block), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
