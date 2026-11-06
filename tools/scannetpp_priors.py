"""Rebuild the metric size priors from ScanNet++ instead of ScanNet200 scans.

Measured on the 48 development scenes, the statistics carried in
``metric-priors-train.json`` are systematically too large: a cup's prior diagonal is
0.238 m while ScanNet++ annotations put a cup at roughly 0.17 m, and a socket's prior
is 0.227 m against 0.11 m. The cause is where the numbers come from -- an observed
ScanNet mesh inflates and truncates an object depending on how it was scanned, and the
rare classes only have a few dozen such samples (cup 52, socket 6).

ScanNet++ annotates instances by hand on laser scans and stores a metric oriented
bounding box per instance (``obb.axesLengths``), which is both unbiased by a single
view and available for hundreds of scenes. This tool turns those annotations into a
prior file with exactly the schema ``category_priors.class_posterior`` already reads,
so v2 and v3 can be compared without touching any consumer.

    python tools/scannetpp_priors.py --raw-root /mnt/3dgs-archive/scannetpp_raw \
        --output configs/baseline/scannetpp-priors-v3.json \
        --report outputs/prior-v2-vs-v3.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DIMENSION_FLOOR_M = 1e-4
# raw ScanNet++ annotation label -> canonical class name shared with the v2 priors
RAW_TO_CANONICAL = {
    "cup": "cup", "mug": "cup",
    "trash can": "trash can", "trash bin": "trash can",
    "book": "book", "books": "book",
    "lamp": "lamp",
    "phone": "phone", "telephone": "phone",
    "speaker": "speaker",
    "switch": "switch",
    "socket": "socket",
    "vase": "vase",
    "remote": "remote",
    "key": "key",
    "chair": "chair", "table": "table", "desk": "table",
    "cabinet": "cabinet", "bed": "bed", "sofa": "sofa", "couch": "sofa",
    "shelf": "cabinet",
    "door": "door", "window": "window",
    "wall": "wall", "floor": "floor", "ceiling": "ceiling",
    "person": "person",
    "picture": "painting", "painting": "painting",
    "plant": "plant", "potted plant": "plant",
    "tv": "tv", "television": "tv",
    "computer tower": "computer",
    "fan": "fan", "refrigerator": "refrigerator",
}


def _shrunk_covariance(samples: np.ndarray, shrinkage: float) -> np.ndarray:
    dimension = samples.shape[1]
    if len(samples) < 2:
        return np.eye(dimension)
    covariance = np.atleast_2d(np.cov(samples.T, bias=False))
    diagonal = np.diag(np.diag(covariance))
    return (1.0 - shrinkage) * covariance + shrinkage * diagonal + np.eye(dimension) * 1e-8


def collect_samples(raw_root: Path, *, max_axis: float, min_axis: float):
    """Per canonical class, the instance dimension triples from every annotation file."""
    samples: dict[str, list[np.ndarray]] = defaultdict(list)
    raw_counts: Counter = Counter()
    skipped: Counter = Counter()
    files = sorted(raw_root.glob("data/*/scans/segments_anno.json"))
    for path in files:
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            skipped["unreadable"] += 1
            continue
        for group in payload.get("segGroups", []):
            label = str(group.get("label", "")).strip().lower()
            raw_counts[label] += 1
            canonical = RAW_TO_CANONICAL.get(label)
            if canonical is None:
                continue
            axes = (group.get("obb") or {}).get("axesLengths")
            if not axes or len(axes) != 3:
                skipped["no_obb"] += 1
                continue
            dims = np.sort(np.asarray(axes, dtype=np.float64))[::-1]
            if not np.isfinite(dims).all():
                skipped["non_finite"] += 1
                continue
            if dims[2] < min_axis:
                skipped["degenerate_axis"] += 1
                continue
            if dims[0] > max_axis:
                skipped["outlier_axis"] += 1
                continue
            samples[canonical].append(dims)
    return samples, raw_counts, skipped, len(files)


def _trim_outliers(matrix: np.ndarray, low: float, high: float) -> np.ndarray:
    """Keep instances inside the per-axis quantile window (robust to annotation slips)."""
    if len(matrix) < 20:
        return matrix
    lower = np.quantile(matrix, low, axis=0)
    upper = np.quantile(matrix, high, axis=0)
    keep = np.all((matrix >= lower) & (matrix <= upper), axis=1)
    return matrix[keep] if keep.sum() >= 10 else matrix


def build_priors(samples, *, shrinkage: float, reliability_k: float,
                 min_samples: int, low: float, high: float, source: dict) -> dict:
    names = sorted(samples)
    count = len(names)
    mean = np.zeros((count, 3))
    std = np.ones((count, 3))
    covariance = np.tile(np.eye(3), (count, 1, 1))
    ratios_mean = np.zeros((count, 2))
    ratios_std = np.ones((count, 2))
    ratios_cov = np.tile(np.eye(2), (count, 1, 1))
    quantiles = np.zeros((count, 3, 3))
    reliability = np.zeros(count)
    counts = np.zeros(count, dtype=np.int64)
    valid = np.ones(count, dtype=bool)
    used = np.zeros(count, dtype=np.int64)

    for position, name in enumerate(names):
        matrix = np.stack(samples[name])
        matrix = _trim_outliers(matrix, low, high)
        used[position] = len(matrix)
        counts[position] = len(samples[name])
        if len(matrix) < min_samples:
            valid[position] = False
            reliability[position] = len(matrix) / (len(matrix) + reliability_k)
            continue
        logs = np.log(np.maximum(matrix, DIMENSION_FLOOR_M))
        mean[position] = logs.mean(axis=0)
        std[position] = logs.std(axis=0, ddof=1)
        covariance[position] = _shrunk_covariance(logs, shrinkage)
        quantiles[position] = np.quantile(logs, [0.05, 0.5, 0.95], axis=0).T
        ratio = np.stack([logs[:, 1] - logs[:, 0], logs[:, 2] - logs[:, 0]], axis=1)
        ratios_mean[position] = ratio.mean(axis=0)
        ratios_std[position] = np.maximum(ratio.std(axis=0, ddof=1), 1e-3)
        ratios_cov[position] = _shrunk_covariance(ratio, shrinkage)
        reliability[position] = len(matrix) / (len(matrix) + reliability_k)

    total = max(int(counts.sum()), 1)
    return {
        "schema": "saga-metric-priors-scannetpp-v3",
        "source": source,
        "class_names": names,
        "counts": counts.tolist(),
        "samples_used_after_outlier_trim": used.tolist(),
        "valid": valid.tolist(),
        "log_dimensions_mean": mean.tolist(),
        "log_dimensions_std": std.tolist(),
        "log_dimensions_cov": covariance.tolist(),
        "log_ratios_mean": ratios_mean.tolist(),
        "log_ratios_std": ratios_std.tolist(),
        "log_ratios_cov": ratios_cov.tolist(),
        "quantiles_log_dimensions": quantiles.tolist(),
        "reliability": reliability.tolist(),
        "frequency": (np.log(np.maximum(counts, 1) / total)).tolist(),
        "diagnostics": {
            "shrinkage": shrinkage,
            "reliability_k": reliability_k,
            "min_samples": min_samples,
            "outlier_window": [low, high],
            "dimension_floor_m": DIMENSION_FLOOR_M,
            "classes": count,
            "classes_valid": int(valid.sum()),
        },
    }


def compare_with_v2(v3: dict, v2_path: Path | None) -> dict:
    if v2_path is None or not v2_path.is_file():
        return {}
    v2 = json.loads(v2_path.read_text())
    v2_names = [str(name).lower() for name in v2["class_names"]]
    v2_index = {name: position for position, name in enumerate(v2_names)}
    rows = []
    for position, name in enumerate(v3["class_names"]):
        if name not in v2_index:
            continue
        v2_position = v2_index[name]
        if not np.isfinite(np.asarray(v2["log_dimensions_mean"][v2_position], float)).all():
            continue
        v2_dims = np.exp(np.asarray(v2["log_dimensions_mean"][v2_position], float))
        v3_logs = np.asarray(v3["log_dimensions_mean"][position], float)
        v3_dims = np.exp(v3_logs) if np.isfinite(v3_logs).all() else None
        if v3_dims is None:
            continue
        rows.append({
            "class": name,
            "v2_dimensions_m": [round(float(value), 3) for value in v2_dims],
            "v3_dimensions_m": [round(float(value), 3) for value in v3_dims],
            "v2_diagonal_m": round(float(np.linalg.norm(v2_dims)), 3),
            "v3_diagonal_m": round(float(np.linalg.norm(v3_dims)), 3),
            "diagonal_ratio_v2_over_v3": round(float(np.linalg.norm(v2_dims) /
                                                     max(np.linalg.norm(v3_dims), 1e-6)), 3),
            "v2_samples": int(v2["counts"][v2_position]),
            "v3_samples": int(v3["counts"][position]),
        })
    rows.sort(key=lambda row: -row["diagonal_ratio_v2_over_v3"])
    return {"comparison": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path,
                        default=Path("/mnt/3dgs-archive/scannetpp_raw"))
    parser.add_argument("--output", type=Path,
                        default=Path("configs/baseline/scannetpp-priors-v3.json"))
    parser.add_argument("--report", type=Path, default=Path("outputs/prior-v2-vs-v3.json"))
    parser.add_argument("--v2", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--min-axis", type=float, default=0.005)
    parser.add_argument("--max-axis", type=float, default=20.0)
    parser.add_argument("--shrinkage", type=float, default=0.1)
    parser.add_argument("--reliability-k", type=float, default=20.0)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--trim", type=float, nargs=2, default=(0.01, 0.99))
    args = parser.parse_args()

    samples, raw_counts, skipped, files = collect_samples(
        args.raw_root, max_axis=args.max_axis, min_axis=args.min_axis)
    if not samples:
        raise SystemExit("no annotated instances found")
    source = {
        "dataset": "scannetpp",
        "annotation": "scans/segments_anno.json obb.axesLengths (metres)",
        "annotation_files": files,
        "raw_label_total": int(sum(raw_counts.values())),
        "label_mapping": RAW_TO_CANONICAL,
        "skipped": dict(skipped),
    }
    priors = build_priors(samples, shrinkage=args.shrinkage,
                          reliability_k=args.reliability_k,
                          min_samples=args.min_samples,
                          low=args.trim[0], high=args.trim[1], source=source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(priors), encoding="utf-8")

    report = {
        "annotation_files": files,
        "per_class_samples": {name: len(values) for name, values in sorted(samples.items())},
        "classes": len(priors["class_names"]),
        "classes_valid": priors["diagnostics"]["classes_valid"],
    }
    report.update(compare_with_v2(priors, args.v2))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"output": str(args.output), "classes": report["classes"],
                      "valid": report["classes_valid"], "files": files,
                      "per_class": report["per_class_samples"],
                      "skipped": dict(skipped)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
