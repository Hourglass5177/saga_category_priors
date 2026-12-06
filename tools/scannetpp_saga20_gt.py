"""Convert raw-vocabulary ScanNet++ GT (``scannetpp_gt.py --vocab raw``) to SAGA20 ids.

The evaluator (``category_priors.evaluator``) reads ``coords/semantic/instance`` with
``semantic`` indexing the SAGA20 class list. ScanNet++ raw labels use their own names
("power socket", "office chair", "mug"), so the project taxonomy's ``scannetpp`` table
(ScanNet200 names) matches few of them. ``RAW_TO_SAGA`` below is an explicit, conservative
synonym table: a raw name is mapped only when it is unambiguously the SAGA20 object.
Kept out on purpose (to stay comparable with the ScanNet GT): ceiling lamps / light
fixtures (ScanNet200 keeps "ceiling light" apart from "lamp"), monitors (apart from tv),
sofa chairs, plant pots, exhaust fans, chargers, stands.

Instance ``i`` of a scene has raw class ``instance_classes[i]`` (index 0 is
"<background>"; using ``[i - 1]`` was a real bug on 2026-11-20). Vertices of unmapped
classes get ``semantic = -1`` (void), exactly like non-SAGA20 vertices in the ScanNet GT.

With ``--ply`` the fraction of Gaussians within ``--radius`` of a GT vertex is reported
(``tools/tail_ap.py`` stops below 0.90), so alignment problems show up before evaluation.

    python tools/scannetpp_saga20_gt.py --gt-raw <benchmark/gt_raw> \
        --scenes configs/benchmark/scannetpp_teacher.json --output <benchmark/gt_saga20>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW_TO_SAGA = {
    "chair": "chair", "office chair": "chair",
    "table": "table", "desk": "table",
    "plant": "plant",
    "tv": "tv", "television": "tv",
    "picture": "painting", "painting": "painting",
    "sofa": "sofa", "couch": "sofa",
    "cabinet": "cabinet", "kitchen cabinet": "cabinet", "storage cabinet": "cabinet",
    "cupboard": "cabinet", "open cabinet": "cabinet",
    "bed": "bed",
    "power socket": "socket", "socket": "socket", "outlet": "socket",
    "book": "book", "books": "book",
    "light switch": "switch",
    "door": "door",
    "window": "window",
    "lamp": "lamp", "table lamp": "lamp", "wall lamp": "lamp", "desk lamp": "lamp",
    "speaker": "speaker",
    "fan": "fan", "pedestal fan": "fan",
    "refrigerator": "refrigerator", "fridge": "refrigerator",
    "cup": "cup", "mug": "cup",
    "telephone": "phone", "phone": "phone",
    "trash can": "trash can", "trash bin": "trash can", "dustbin": "trash can",
}


def convert(raw_npz: Path, raw_json: Path, saga: list[str]) -> tuple[dict, dict]:
    payload = np.load(raw_npz)
    meta = json.loads(raw_json.read_text(encoding="utf-8"))
    coords = np.asarray(payload["coords"], dtype=np.float64)
    instance = np.asarray(payload["instance"], dtype=np.int64)
    names = meta["instance_classes"]
    if names[0] != "<background>":
        raise ValueError(f"{raw_json}: instance_classes[0] must be <background>")
    saga_index = {name: i for i, name in enumerate(saga)}
    lut = np.full(len(names), -1, dtype=np.int64)
    for i, name in enumerate(names):
        if i == 0:
            continue
        target = RAW_TO_SAGA.get(str(name).strip().lower())
        if target is not None:
            lut[i] = saga_index[target]
    semantic = np.full(len(instance), -1, dtype=np.int64)
    valid = (instance > 0) & (instance < len(lut))
    semantic[valid] = lut[instance[valid]]
    out_instance = np.where(semantic >= 0, instance, -1)
    return ({"coords": coords, "semantic": semantic, "instance": out_instance},
            {"mapped_instances": int(np.count_nonzero(lut >= 0))})


def instance_stats(arrays: dict, saga: list[str], small_diag: float,
                   min_vertices: int) -> dict[str, list[int]]:
    """Per class: [instances >= min_vertices, of which small (PCA diag <= small_diag)]."""
    from category_priors.evaluator import obb_diagonal

    stats: dict[str, list[int]] = {}
    semantic, instance, coords = arrays["semantic"], arrays["instance"], arrays["coords"]
    for value in np.unique(instance[instance > 0]):
        mask = instance == value
        if int(mask.sum()) < min_vertices:
            continue
        name = saga[int(semantic[mask][0])]
        entry = stats.setdefault(name, [0, 0])
        entry[0] += 1
        entry[1] += int(obb_diagonal(coords[mask]) <= small_diag)
    return stats


def mapped_fraction(coords: np.ndarray, ply: Path, radius: float) -> float:
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ply_xyz

    xyz = load_ply_xyz(ply)
    distance, _ = cKDTree(coords).query(xyz, k=1, distance_upper_bound=radius, workers=-1)
    return float(np.mean(np.isfinite(distance)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt-raw", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True,
                        help='JSON {"scenes": {sid: scene_root, ...}}')
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-vertices", type=int, default=100)
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.taxonomy import load_taxonomy

    saga = [name.lower() for name in load_taxonomy().canonical_classes]
    small_diag = load_evaluation_strata().small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)
    report, totals = {}, {}
    for sid, root in scenes.items():
        arrays, info = convert(args.gt_raw / f"{sid}.npz", args.gt_raw / f"{sid}.json", saga)
        np.savez_compressed(args.output / f"{sid}.npz", **arrays)
        stats = instance_stats(arrays, saga, small_diag, args.min_vertices)
        for name, (count, small) in stats.items():
            entry = totals.setdefault(name, [0, 0])
            entry[0] += count
            entry[1] += small
        ply = Path(root) / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        fraction = mapped_fraction(arrays["coords"], ply, args.radius) if ply.is_file() else None
        report[sid] = {**info, "classes": stats, "gaussians_within_radius": fraction}
        print(f"{sid}: mapped instances {info['mapped_instances']}, "
              f"gaussians within {args.radius} m: {fraction}", flush=True)
    summary = {"radius_m": args.radius, "min_vertices": args.min_vertices,
               "small_diag_m": small_diag, "raw_to_saga": RAW_TO_SAGA,
               "totals_instances_and_small": dict(sorted(totals.items())),
               "small_total": sum(v[1] for v in totals.values()), "scenes": report}
    (args.output / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False,
                                                          indent=1), encoding="utf-8")
    print(json.dumps({"totals [all, small]": summary["totals_instances_and_small"],
                      "small_total": summary["small_total"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
