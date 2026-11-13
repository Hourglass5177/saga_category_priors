"""AUC of the four residual scores over every block, with a permutation control.

The top-K comparison only looks at 940 blocks; this one scores all of them, which is the cheapest
way to buy statistical power without more scenes. It is a diagnostic: the size law is fitted on
the same residuals it scores, so the number says "how separable are these signals", not "how well
does it generalise".

    python tools/residual_auc.py --dataset ../outputs/residual_dev.json \
        --dataset ../outputs/residual_hold.json --output ../outputs/residual_auc.json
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--clip-scores", type=Path, required=True)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tools.class_scale_cluster import prior_scales as scales_of
    from tools.noise_rescue import prior_name

    rows = []
    for path in args.dataset:
        rows += json.loads(Path(path).read_text(encoding="utf-8"))["rows"]
    scores = json.loads(args.clip_scores.read_text(encoding="utf-8"))
    scales = scales_of(args.priors)

    law, structure = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["gt_class"] and row["purity"] >= 0.6 and row["full_extent"] > 0:
            key = prior_name(str(row["gt_class"]).lower())
            law[key].append(float(np.log(row["residual_extent"]) - np.log(row["full_extent"])))
            structure[key].append(row["planarity"])
    law = {k: (float(np.median(v)), float(max(np.std(v), 0.15))) for k, v in law.items()}
    structure = {k: (float(np.median(v)), float(max(np.std(v), 0.1))) for k, v in structure.items()}
    overall = ((float(np.median([v[0] for v in law.values()])), float(np.mean([v[1] for v in law.values()])))
               if law else (-0.7, 0.6))

    prepared = []
    for row in rows:
        entry = scores.get(row["scene"], {}).get(str(row["blob"]))
        if not entry:
            continue
        weights = np.exp(np.asarray(entry["scores"], dtype=float)
                         - np.max(entry["scores"]))
        weights /= weights.sum()
        q = dict(zip([prior_name(name) for name in entry["classes"]], weights))
        prepared.append((row, q, row["purity"] >= 0.6 and row["in_vocab"]))
    positives = sum(1 for _, _, target in prepared if target)
    print(f"可用候选 {len(prepared)}，正样本 {positives}", flush=True)

    def value(row, q, arm, mapping):
        if arm == "A":
            return (np.log(max(row["support"], 1)) + np.log(max(row["connectivity"], 1e-3))
                    - abs(np.log(max(row["aspect"], 1e-3))))
        fragment = float(np.log(max(row["residual_extent"], 1e-6)))
        total = 0.0
        for key, weight in q.items():
            scale = scales.get(key)
            if scale is None:
                continue
            if arm == "B":
                target, sigma = float(np.log(scale)), 0.5
            else:
                mu, sigma = mapping.get(key, overall)
                target = float(np.log(scale)) + mu
            total += weight * np.exp(-((fragment - target) ** 2) / (2 * sigma ** 2))
        if arm == "D":
            plan = row["planarity"]
            mu_p, sigma_p = structure.get(max(q, key=lambda k: q[k]) if q else "", (0.6, 0.15))
            total = 0.5 * total + 0.5 * float(
                np.exp(-((plan - mu_p) ** 2) / (2 * sigma_p ** 2)))
        return total

    def auc(arm, mapping):
        pos = [value(row, q, arm, mapping) for row, q, target in prepared if target]
        neg = [value(row, q, arm, mapping) for row, q, target in prepared if not target]
        if not pos or not neg:
            return float("nan")
        wins = sum((1.0 if x > y else (0.5 if x == y else 0.0)) for x in pos for y in neg)
        return wins / (len(pos) * len(neg))

    keys = sorted(law)
    rng = np.random.default_rng(0)
    result = {}
    for arm in ("A", "B", "C", "D"):
        result[arm] = {"auc": round(float(auc(arm, law)), 4)}
        print(f"{arm}: AUC {result[arm]['auc']:.4f}", flush=True)
    for arm in ("C", "D"):
        draws = []
        for _ in range(args.draws):
            shuffled = dict(zip(keys, rng.permutation(list(law.values()))))
            draws.append(auc(arm, shuffled))
        true = result[arm]["auc"]
        better = sum(1 for d in draws if d >= true)
        result[arm]["permutation"] = {"mean": round(float(np.mean(draws)), 4),
                                      "max": round(float(np.max(draws)), 4),
                                      "p": round((1 + better) / (1 + len(draws)), 4)}
        print(f"{arm} 置换: 均值 {np.mean(draws):.4f} 最大 {np.max(draws):.4f} "
              f"p={result[arm]['permutation']['p']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"blocks": len(prepared), "positives": positives,
                                       "arms": result}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
