"""Four ways to score a residual block, all on the real residuals and a fixed budget.

A  generic geometry only        -- support, aspect, connectivity
B  complete-object size         -- distance to the class's whole-object extent
C  class-conditioned residual   -- distance to P(residual_extent | class), fitted on the real
                                   residuals of the development scenes
D  C plus local structure       -- adds how well the block's planarity matches its class

Every arm ranks the same candidates and keeps the same number per scene, so the comparison asks
"which score picks real object material out of the debris", not "which one admits more".

    python tools/residual_arms.py --dataset ../outputs/residual_dev.json \
        --clip-scores ../outputs/blob_scores_all.json --output ../outputs/residual_arms.json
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


def zscore(values: np.ndarray) -> np.ndarray:
    spread = float(values.std())
    return (values - values.mean()) / (spread if spread > 1e-9 else 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--extra-dataset", type=Path, action="append", default=[],
                        help="additional residual datasets, for a larger diagnostic sample")
    parser.add_argument("--clip-scores", type=Path, required=True)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--budget", type=int, default=20, help="candidates kept per scene")
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tools.noise_rescue import prior_name
    from tools.class_scale_cluster import prior_scales as scales_of

    rows = json.loads(args.dataset.read_text(encoding="utf-8"))["rows"]
    for extra in args.extra_dataset:
        rows += json.loads(extra.read_text(encoding="utf-8"))["rows"]
    scores = json.loads(args.clip_scores.read_text(encoding="utf-8"))
    scales = scales_of(args.priors)

    # the residual-size law is fitted on this same set of real residuals, per class
    per_class = defaultdict(list)
    planarity_of = defaultdict(list)
    for row in rows:
        if row["gt_class"] and row["purity"] >= 0.6 and row["full_extent"] > 0:
            key = prior_name(str(row["gt_class"]).lower())
            ratio = float(np.log(row["residual_extent"]) - np.log(row["full_extent"]))
            per_class[key].append(ratio)
            planarity_of[key].append(row["planarity"])
    law = {key: (float(np.median(values)), float(max(np.std(values), 0.15)))
           for key, values in per_class.items()}
    structure = {key: (float(np.median(values)), float(max(np.std(values), 0.1)))
                 for key, values in planarity_of.items()}
    overall = (float(np.median([v[0] for v in law.values()])) if law else -0.7,
               float(np.mean([v[1] for v in law.values()])) if law else 0.6)

    def clip_of(row):
        entry = scores.get(row["scene"], {}).get(str(row["blob"]))
        if not entry:
            return {}
        names = [str(name) for name in entry["classes"]]
        weights = np.asarray(entry["scores"], dtype=float)
        weights = np.exp(weights - weights.max())
        weights = weights / weights.sum()
        return dict(zip([prior_name(name) for name in names], weights))

    def score(row, arm: str, q: dict, rng=None) -> float:
        if arm == "A":
            return (np.log(max(row["support"], 1)) + np.log(max(row["connectivity"], 1e-3))
                    - abs(np.log(max(row["aspect"], 1e-3))))
        fragment = float(np.log(max(row["residual_extent"], 1e-6)))
        total = 0.0
        if not q:
            return -9.0
        for key, weight in q.items():
            scale = scales.get(key)
            if scale is None:
                continue
            if arm == "B":
                target, sigma = float(np.log(scale)), 0.5
            else:
                mu, sigma = law.get(key, overall)
                target = float(np.log(scale)) + mu
            total += weight * np.exp(-((fragment - target) ** 2) / (2 * sigma ** 2))
        if arm == "D":
            plan = row["planarity"]
            bonus = np.mean([weight * np.exp(-((plan - structure.get(key, (0.6, 0.15))[0]) ** 2)
                                             / (2 * structure.get(key, (0.6, 0.15))[1] ** 2))
                             for key, weight in q.items()]) if q else 0.0
            total = 0.5 * total + 0.5 * bonus
        return float(total)

    def auc_of(arm: str, permutation: int | None = None):
        """Discrimination over every residual block, which uses far more data than top-K."""
        rng = np.random.default_rng(permutation if permutation is not None else args.seed)
        keys = sorted(law)
        shuffled = (dict(zip(keys, rng.permutation(list(law.values()))))
                    if permutation is not None else None)
        pos, neg = [], []
        for row in rows:
            q = clip_of(row)
            if not q:
                continue
            value = (score(row, arm, q, rng) if shuffled is None
                     else score_shuffled(row, arm, q, shuffled))
            target = row["purity"] >= 0.6 and row["in_vocab"]
            (pos if target else neg).append(value)
        if not pos or not neg:
            return float("nan"), len(pos), len(neg)
        wins = sum((1.0 if x > y else (0.5 if x == y else 0.0)) for x in pos for y in neg)
        return wins / (len(pos) * len(neg)), len(pos), len(neg)

    def evaluate(arm: str, permutation: int | None = None) -> tuple[int, int]:
        rng = np.random.default_rng(permutation if permutation is not None else args.seed)
        keys = sorted(law)
        shuffled = dict(zip(keys, rng.permutation(list(law.values())))) if permutation is not None else None
        by_scene = defaultdict(list)
        for row in rows:
            by_scene[row["scene"]].append(row)
        kept_positive = kept_total = 0
        for scene, items in by_scene.items():
            scored = []
            for row in items:
                q = clip_of(row)
                value = (score(row, arm, q, rng) if shuffled is None
                         else score_shuffled(row, arm, q, shuffled))
                scored.append((value, row))
            scored.sort(key=lambda item: -item[0])
            for _, row in scored[: args.budget]:
                kept_total += 1
                kept_positive += int(row["purity"] >= 0.6 and row["in_vocab"])
        return kept_positive, kept_total

    def score_shuffled(row, arm, q, shuffled):
        if not q:
            return -9.0
        fragment = float(np.log(max(row["residual_extent"], 1e-6)))
        total = 0.0
        for key, weight in q.items():
            scale = scales.get(key)
            if scale is None:
                continue
            law_key = key if key in law else None
            mu, sigma = (law.get(law_key, overall) if law_key else overall)
            if shuffled and law_key in shuffled:
                mu, sigma = shuffled[law_key]
            total += weight * np.exp(-((fragment - (float(np.log(scale)) + mu)) ** 2)
                                     / (2 * sigma ** 2))
        return float(total)

    result = {}
    for arm in ("A", "B", "C", "D"):
        positive, total = evaluate(arm)
        result[arm] = {"precision": round(positive / max(total, 1), 4),
                       "kept": total, "positive": positive}
        print(f"{arm}: AUC {area:.4f} precision {total} 鍛戒腑 {positive} 绮惧害 {positive/max(total,1):.3f}", flush=True)
    for arm in ("C", "D"):
        draws = []
        for draw in range(1, args.draws + 1):
            positive, total = evaluate(arm, permutation=draw)
            draws.append(positive / max(total, 1))
        true = result[arm]["precision"]
        better = sum(1 for value in draws if value >= true)
        aucs = [auc_of(arm, permutation=draw)[0] for draw in range(1, 41)]
        result[arm]["permutation"] = {"auc_mean": round(float(np.mean(aucs)), 4),
                                      "auc_max": round(float(np.max(aucs)), 4),
                                      "mean": round(float(np.mean(draws)), 4),
                                      "max": round(float(np.max(draws)), 4),
                                      "p": round((1 + better) / (1 + len(draws)), 4)}
        print(f"{arm} 缃崲: 鍧囧€?{np.mean(draws):.3f} 鏈€澶?{np.max(draws):.3f} "
              f"p={result[arm]['permutation']['p']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"budget": args.budget, "arms": result,
                                       "classes_fitted": len(law)},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"classes_fitted": len(law)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
