"""Measure local structure at each class's own size, then ask whether the classes differ.

The earlier attempt measured structure with a fixed 16-neighbour PCA. At 3.5 cm every category
looks like the same thick surface: the per-class medians spanned only 0.694-0.746, so the
class-conditioned smoothing could not differ from the uniform one.

The hypothesis here is that the *window* was wrong, not the statistic. A table top only reads
as a plane over half a metre; a cup handle only reads as a rod over a few centimetres. So the
neighbourhood radius for Gaussian i becomes r_c of its predicted class, taken from the size
priors (``prior_scales``: exp of the longest logged axis).

This tool only measures. If the classes still fail to separate at their own scale, the
structural prior is closed rather than retuned.

    python tools/structure_scale.py --predictions ../outputs/tile0.8_clip \
        --scenes ../scratch/scenes6f.json --radius-mode class --output ../outputs/struct_class.json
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

from category_priors.evaluator import load_ply_xyz  # noqa: E402
from tools.class_smooth import DEFAULT_FEATURES, DEFAULT_ROOT, POINT_CLOUD, point_classes  # noqa: E402
from tools.class_scale_cluster import prior_scales  # noqa: E402

MIN_NEIGHBOURS = 8


def radii_for(codes: np.ndarray, names: list[str], scales: dict[str, float],
              mode: str, seed: int = 0) -> np.ndarray:
    """One measurement radius per Gaussian, chosen by its predicted class."""
    known = [name for name in names if name in scales]
    fallback = float(np.median([scales[name] for name in known])) if known else 0.1
    table = {name: scales.get(name, fallback) for name in names}
    if mode == "shuffled" and len(known) > 1:
        # identical multiset of radii, only the class pairing destroyed: this is what tells a
        # real class effect apart from merely choosing a different window size
        order = np.random.default_rng(seed).permutation(len(names))
        table = {name: table[names[order[position]]] for position, name in enumerate(names)}
    per_class = np.asarray([table[name] for name in names], dtype=np.float64) if names else np.zeros(0)
    radii = np.full(len(codes), fallback, dtype=np.float64)
    inside = codes >= 0
    radii[inside] = per_class[codes[inside]]
    return radii


def structure_at(xyz: np.ndarray, radii: np.ndarray, neighbours: np.ndarray,
                 distances: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Non-planarity inside each Gaussian's own radius, masked covariance (padded rows excluded)."""
    width = neighbours.shape[1]
    structure = np.empty(len(xyz), dtype=np.float64)
    for start in range(0, len(xyz), chunk):
        stop = min(start + chunk, len(xyz))
        points = xyz[neighbours[start:stop]]
        mask = distances[start:stop] <= radii[start:stop, None]
        mask[:, :MIN_NEIGHBOURS] = True                 # too few inside: keep the nearest ring
        weight = mask[:, :, None].astype(np.float64)
        count = weight.sum(axis=1).clip(min=1.0)
        centre = (points * weight).sum(axis=1) / count
        centred = (points - centre[:, None, :]) * weight  # padded rows contribute nothing
        covariance = np.einsum("nki,nkj->nij", centred, centred) / count[:, :, None]
        eigenvalues = np.linalg.eigvalsh(covariance)
        planarity = ((eigenvalues[:, 1] - eigenvalues[:, 0])
                     / np.maximum(eigenvalues[:, 2], 1e-12))
        structure[start:stop] = 1.0 - planarity
    return structure


def between_class(structure: np.ndarray, codes: np.ndarray) -> tuple[float, dict]:
    """Medians per class, the span between them, and the variance share they explain."""
    medians, counts = {}, {}
    for code in np.unique(codes[codes >= 0]).tolist():
        members = structure[codes == code]
        medians[int(code)] = float(np.median(members))
        counts[int(code)] = int(len(members))
    values = np.asarray(list(medians.values()))
    span = float(values.max() - values.min()) if len(values) > 1 else 0.0
    inside = codes >= 0
    if inside.sum() > 1 and len(values) > 1:
        means = np.full(codes.max() + 1, np.nan)
        for code, median in medians.items():
            means[code] = structure[codes == code].mean()
        residuals = structure[inside] - means[codes[inside]]
        total = ((structure[inside] - structure[inside].mean()) ** 2).sum()
        eta2 = float(1.0 - (residuals ** 2).sum() / max(total, 1e-12))
    else:
        eta2 = 0.0
    return span, {"medians": medians, "counts": counts, "eta2": eta2}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--radius-mode", choices=("fixed", "class", "shuffled"), default="class")
    parser.add_argument("--k", type=int, default=16, help="neighbours used by --radius-mode fixed")
    parser.add_argument("--max-neighbours", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    scales = prior_scales(args.priors)
    report = []
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        payload = json.loads(source.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        codes, names = point_classes(labels, payload["instances"])
        if args.radius_mode == "fixed":
            width = min(args.k, len(xyz))
            radii = np.full(len(xyz), np.inf)
        else:
            width = min(args.max_neighbours, len(xyz))
            radii = radii_for(codes, names, scales, args.radius_mode, args.seed)
        tree = cKDTree(xyz)
        distances, neighbours = tree.query(xyz, k=width, workers=-1)
        distances = np.asarray(distances, np.float64).reshape(len(xyz), width)
        neighbours = np.asarray(neighbours, np.int64).reshape(len(xyz), width)
        structure = structure_at(xyz, radii, neighbours, distances)
        span, detail = between_class(structure, codes)
        named = {names[code]: round(value, 3) for code, value in detail["medians"].items()
                 if code < len(names)}
        report.append({"scene": scene, "span": round(span, 3), "eta2": round(detail["eta2"], 3),
                       "per_class": named, "counts": detail["counts"]})
        print(f"{scene}: span={span:.3f} eta2={detail['eta2']:.3f} "
              f"{len(named)} classes", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"mode": args.radius_mode, "scenes": report},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    spans = [row["span"] for row in report]
    etas = [row["eta2"] for row in report]
    print(json.dumps({"mode": args.radius_mode, "scenes": len(report),
                      "median_span": round(float(np.median(spans)), 3) if spans else None,
                      "median_eta2": round(float(np.median(etas)), 3) if etas else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
