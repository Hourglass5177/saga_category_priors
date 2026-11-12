"""Pick the acceptance threshold on the development scenes, then freeze it.

Choosing ``t`` while looking at the test scenes makes the gain uninterpretable. This script
sweeps ``t`` on ``dev`` only, keeps the largest-recall threshold whose precision still meets a
budget, and writes it down so the holdout run cannot peek.

    python tools/select_threshold.py --sizes none gaussian --scenes ../outputs/split.json \
        --budget 0.134 --output ../outputs/thresholds.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> dict:
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f"命令失败: {' '.join(command)}\n{result.stderr.decode()[-800:]}")
    return {}


def evaluate(predictions: Path, scenes: Path, gt: Path, saga_root: Path, out: Path) -> dict:
    run([sys.executable, str(ROOT / "tools/target_eval.py"), "--predictions", str(predictions),
         "--gt", str(gt), "--saga-root", str(saga_root), "--scenes", str(scenes),
         "--formation", "--class-aware", "--output", str(out)])
    return json.loads(out.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", default=["none", "gaussian"])
    parser.add_argument("--rescue-mode", choices=("class", "fragment"), default="class")
    parser.add_argument("--fragment-model", type=Path, default=None)
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50])
    parser.add_argument("--budget", type=float, default=0.134,
                        help="precision the chosen threshold must not fall below")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--clip-scores", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/"
                                     "cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--work", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/scratch/threshold"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    split = json.loads(args.split.read_text(encoding="utf-8"))
    dev_scenes = args.work / "dev.json"
    args.work.mkdir(parents=True, exist_ok=True)
    dev_scenes.write_text(json.dumps({"scenes": split["dev"]}), encoding="utf-8")

    chosen = {}
    for size_mode in args.sizes:
        rows = []
        for threshold in args.thresholds:
            out = args.work / f"rescue_{args.rescue_mode}_{size_mode}_{threshold:.2f}"
            run([sys.executable, str(ROOT / "tools/noise_rescue.py"),
                 "--predictions", str(args.predictions), "--scenes", str(dev_scenes),
                 "--xyz-root", str(args.xyz_root), "--size-mode", args.rescue_mode,
                 "--spread-mode", size_mode, "--min-points", "40", "--max-aspect", "2.0",
                 "--max-ratio", "1.3", "--class-threshold", f"{threshold:.2f}",
                 "--clip-scores", str(args.clip_scores),
                 *(["--fragment-model", str(args.fragment_model)] if args.fragment_model else []),
                 "--out", str(out)])
            report = evaluate(out, dev_scenes, args.gt, args.xyz_root,
                              args.work / f"eval_{size_mode}_{threshold:.2f}.json")
            precision = report["overall"]["precision"]
            low = report["buckets"]["<1500"].get("strict_hit", 0)
            rows.append({"threshold": threshold, "precision": precision, "low_strict": low})
            print(f"{size_mode} t={threshold:.2f} precision={precision:.3f} low_strict={low}",
                  flush=True)
        feasible = [row for row in rows if row["precision"] >= args.budget]
        pool = feasible or rows
        best = max(pool, key=lambda row: (row["low_strict"], row["precision"]))
        chosen[f"{args.rescue_mode}_{size_mode}"] = {"threshold": best["threshold"], "dev": best,
                             "feasible": bool(feasible), "all": rows}
    args.output.write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({mode: {"t": value["threshold"], "feasible": value["feasible"]}
                      for mode, value in chosen.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
