"""Does the ScanNet++ prior actually name ScanNet++ objects better than the ScanNet one?

This is the question the whole prior swap exists to answer, and it can be asked without
reconstructing anything: every ScanNet++ instance already carries a metric oriented
bounding box, so class identification can be measured directly on the annotation.

Three things have to be right for the answer to mean anything:

* **no leakage** -- every evaluation scene is excluded when fitting the prior being
  evaluated, otherwise v3 is scored on its own training data;
* **one ruler** -- both priors are restricted to the classes they *share and have real
  statistics for*, and both are scored with the same rule (which class the box looks
  most like). Classes the old prior never measured (wall, floor) are reported as
  coverage expansion, not as an accuracy gain;
* **honest denominators** -- an instance whose class is absent from the candidate set
  cannot be predicted and must not be counted as a failure of the prior.

    python tools/prior_holdout.py --holdout-scenes scratch/E/shortlist.json \
        --output outputs/prior-holdout.json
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

from tools.scannetpp_priors import (RAW_TO_CANONICAL, build_priors,  # noqa: E402
                                    collect_samples)

TARGET_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")


def load_holdout(path: Path) -> set[str]:
    """Every scene the shortlist knows about, not just its top-ten recommendation."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenes = [item["sid"] for item in payload.get("scenes", [])]
    if not scenes:
        scenes = payload.get("recommended") or []
    if not scenes:
        raise SystemExit("holdout file lists no scenes")
    return set(scenes)


def usable_columns(prior, path: Path | None = None) -> dict[str, int]:
    """Class name -> column, keeping only classes with real statistics.

    ``FusionPriors`` carries means and covariances but not the validity flags, so the
    flags have to come from the file itself. Without this the old prior's wall and floor
    rows -- zero samples, placeholder means of ``[1,1,1]`` -- keep competing as 1.7 m
    classes, and a "gain" against them is coverage, not accuracy.
    """
    import numpy as np

    flags = {}
    if path is not None and Path(path).is_file():
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        names = [str(name).lower() for name in raw.get("class_names", [])]
        valid = raw.get("valid")
        counts = raw.get("counts")
        for index, name in enumerate(names):
            usable = True
            if valid is not None and not bool(valid[index]):
                usable = False
            if counts is not None and int(counts[index]) <= 0:
                usable = False
            flags.setdefault(name, usable)
    column = {}
    for name, index in zip(prior.candidates, prior.prior_columns):
        if flags.get(name, True) is False:
            continue
        if not np.isfinite(np.asarray(prior.mean[index], dtype=float)).all():
            continue
        column.setdefault(name, index)
    return column


def evaluate(prior_path: Path, rows: list[dict], shared: list[str]) -> dict:
    """Top-1 per instance, plus the class the prior picked, so denominators can move."""
    from category_priors.class_posterior import gaussian_logpdf, load_fusion_priors

    prior = load_fusion_priors(prior_path)
    columns = usable_columns(prior)
    usable = [name for name in shared if name in columns]
    if not usable:
        raise SystemExit(f"{prior_path} shares none of the usable candidate classes")
    picked = []
    for row in rows:
        dims = np.asarray(row["dimensions"], dtype=np.float64)
        scores = gaussian_logpdf(np.log(np.maximum(dims, 1e-4)), prior.mean, prior.covariance)
        values = [scores[columns[name]] for name in usable]
        picked.append(usable[int(np.argmax(values))])
    return {"prior": str(prior_path), "candidates": usable, "picked": picked}


def aggregate(result: dict, rows: list[dict], classes: list[str]) -> dict:
    """Micro and macro accuracy over instances whose class the prior can actually name."""
    picked = result["picked"]
    per_class: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "hit": 0})
    for row, chosen in zip(rows, picked):
        if row["class"] not in result["candidates"]:
            continue
        per_class[row["class"]]["n"] += 1
        if chosen == row["class"]:
            per_class[row["class"]]["hit"] += 1
    n = sum(v["n"] for v in per_class.values())
    hits = sum(v["hit"] for v in per_class.values())
    targets = {name: per_class[name] for name in classes if name in per_class}
    target_n = sum(v["n"] for v in targets.values())
    target_hits = sum(v["hit"] for v in targets.values())
    rates = [v["hit"] / v["n"] for v in targets.values() if v["n"]]
    return {
        "instances": n,
        "top1_micro": round(hits / max(n, 1), 4),
        "per_class": {name: dict(values) for name, values in sorted(per_class.items())},
        "target_classes": {
            name: {**values, "rate": round(values["hit"] / max(values["n"], 1), 4)}
            for name, values in sorted(targets.items())
        },
        "target_instances": target_n,
        "target_top1_micro": round(target_hits / max(target_n, 1), 4),
        "target_top1_macro": round(float(np.mean(rates)) if rates else 0.0, 4),
    }


def read_instances(raw_root: Path, scene_ids: set[str] | None) -> list[dict]:
    rows = []
    for path in sorted(raw_root.glob("data/*/scans/segments_anno.json")):
        sid = path.parents[1].name
        if scene_ids is not None and sid not in scene_ids:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for group in payload.get("segGroups", []):
            label = str(group.get("label", "")).strip().lower()
            canonical = RAW_TO_CANONICAL.get(label)
            axes = (group.get("obb") or {}).get("axesLengths")
            if canonical is None or not axes or len(axes) != 3:
                continue
            dims = np.sort(np.asarray(axes, dtype=np.float64))[::-1]
            if not np.isfinite(dims).all() or dims[2] < 0.005 or dims[0] > 20.0:
                continue
            rows.append({"scene": sid, "class": canonical, "dimensions": dims.tolist()})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path,
                        default=Path("/mnt/3dgs-archive/scannetpp_raw"))
    parser.add_argument("--holdout-scenes", type=Path, required=True)
    parser.add_argument("--v2", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-samples", type=int, default=10)
    args = parser.parse_args()

    holdout = load_holdout(args.holdout_scenes)
    rows = read_instances(args.raw_root, holdout)
    if not rows:
        raise SystemExit("the held-out scenes produced no instances")
    kept = read_instances(args.raw_root, None)
    kept = [row for row in kept if Path(row["scene"]).name not in holdout]
    by_class: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in kept:
        by_class[row["class"]].append(np.asarray(row["dimensions"], dtype=np.float64))
    missing = sorted({row["class"] for row in rows} - set(by_class))
    if missing:
        raise SystemExit(f"held-out classes absent from the fit: {missing}")

    fitted_files = sum(
        1 for path in args.raw_root.glob("data/*/scans/segments_anno.json")
        if path.parents[1].name not in holdout
    )
    holdout_prior = build_priors(by_class, shrinkage=0.1, reliability_k=20.0,
                                 min_samples=args.min_samples, low=0.01, high=0.99,
                                 source={"dataset": "scannetpp", "held_out": sorted(holdout)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    holdout_path = args.output.parent / "priors-v3-holdout.json"
    holdout_path.write_text(json.dumps(holdout_prior), encoding="utf-8")

    from category_priors.class_posterior import load_fusion_priors
    v2 = load_fusion_priors(args.v2)
    v3 = load_fusion_priors(holdout_path)
    v2_usable = usable_columns(v2, args.v2)
    v3_usable = usable_columns(v3, holdout_path)
    # one ruler: only classes both priors can actually score enter the accuracy test.
    # A class the old prior never measured (wall, floor) is coverage, not an error.
    shared = [name for name in v2_usable if name in v3_usable]
    coverage_only = sorted(set(v3_usable) - set(v2_usable))
    if not shared:
        raise SystemExit("the two priors share no usable candidate class")

    arms = {"v2": evaluate(args.v2, rows, shared), "v3_holdout": evaluate(holdout_path, rows, shared)}
    from collections import Counter

    counts = Counter(row["class"] for row in rows)
    report = {
        "holdout_scenes": sorted(holdout),
        "holdout_scene_count": len(holdout),
        "holdout_instances": len(rows),
        "annotation_files_used_for_fit": fitted_files,
        "annotation_files_seen": sum(1 for _ in args.raw_root.glob("data/*/scans/segments_anno.json")),
        "shared_candidates": sorted(set(shared)),
        # classes with no usable prior are unpredentable, so they never enter a denominator
        "excluded_from_denominator": {
            name: count for name, count in sorted(counts.items()) if name not in shared
        },
        "coverage_only_in_v3": coverage_only,
    }
    for arm, result in arms.items():
        report[arm] = aggregate(result, rows, list(TARGET_CLASSES))
        report[arm]["usable_candidates"] = result["candidates"]
        # coverage expansion: classes the other prior could not name at all
        report[arm]["classes_without_prior"] = sorted(
            {row["class"] for row in rows} - set(result["candidates"])
        )
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"holdout: {len(holdout)} scenes, {len(rows)} instances, "
          f"fit on {fitted_files} annotation files")
    for arm in ("v2", "v3_holdout"):
        block = report[arm]
        print(f"{arm:12s} micro {block['top1_micro']:.3f} over {block['instances']} instances | "
              f"targets micro {block['target_top1_micro']:.3f} macro {block['target_top1_macro']:.3f} "
              f"over {block['target_instances']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
