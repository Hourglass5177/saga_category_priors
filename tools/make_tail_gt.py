"""Build ground-truth copies that keep only the long-tail instances.

The official evaluator already knows how to ignore regions: a vertex whose
``semantic`` is outside the valid class range is *void*, and a prediction that
falls mostly on void is neither a true nor a false positive (see
``category_priors/evaluator.py``). That is exactly the semantics COCO uses for
``AP_small``, so a long-tail AP needs no change to the evaluator -- only a
ground-truth copy in which the instances we do not want to score have been
turned into void.

Two axes are supported and must not be mixed:

``--mode support``
    keep instances whose Gaussian support is below ``--support``. This is the
    teacher's "小物件" axis and the one the recovery work uses.
``--mode class``
    keep instances of the long-tail classes listed in
    ``category_priors/evaluation_strata.json``. This is the ScanNet200
    long-tail-by-frequency axis.

``--mode support-large``
    keep instances with at least ``--support`` mapped Gaussians; the
    complement of the small-object axis, used for the large-object guardrail.

``--mode class-head``
    keep the complement of the frozen tail-class list; used for the head-class
    AP guardrail.

    python tools/make_tail_gt.py --gt outputs/gt --saga-root <root> \
        --scenes configs/baseline/phase1-scenes.json --mode support --support 1500 \
        --output outputs/gt-tail-support1500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VOID = -1


def instance_support(coords: np.ndarray, instance: np.ndarray, xyz: np.ndarray,
                     radius: float) -> dict[int, int]:
    """Gaussians per GT instance, using the project-wide vertex->Gaussian direction."""
    from scipy.spatial import cKDTree

    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=radius,
                                              workers=-1)
    mapped = np.isfinite(distance)
    inherited = np.zeros(len(xyz), dtype=np.int64)
    inherited[mapped] = instance[nearest[mapped]]
    counts = np.bincount(inherited[inherited > 0])
    return {int(value): int(counts[value]) for value in np.unique(instance[instance >= 0])}


def select_instances(mode: str, counts: dict[int, int], semantic: np.ndarray,
                     instance: np.ndarray, support: int,
                     tail_ids: set[int]) -> set[int]:
    """Instance ids that stay in the scored set."""
    keep_ids: set[int] = set()
    for value in np.unique(instance[instance >= 0]):
        value = int(value)
        if mode == "support":
            # an instance with no mapped Gaussian can never be matched, so scoring it
            # would add a permanent false negative rather than information
            if 0 < counts.get(value, 0) < support:
                keep_ids.add(value)
        elif mode == "support-large":
            # Complement of ``support``: keep instances with enough Gaussian evidence.
            # This is a guardrail/stratification view, not a replacement for overall AP.
            if counts.get(value, 0) >= support:
                keep_ids.add(value)
        elif mode == "class":
            labels = np.unique(semantic[instance == value])
            if any(int(label) in tail_ids for label in labels):
                keep_ids.add(value)
        elif mode == "class-head":
            # All non-tail classes; the tail membership itself comes from the frozen strata.
            labels = np.unique(semantic[instance == value])
            labels = labels[labels >= 0]
            if len(labels) and not any(int(label) in tail_ids for label in labels):
                keep_ids.add(value)
        else:
            keep_ids.add(value)
    return keep_ids


def build(scene: str, gt_path: Path, ply: Path, *, mode: str, support: int,
          tail_ids: set[int], radius: float) -> tuple[dict, dict]:
    payload = np.load(gt_path)
    coords = np.asarray(payload["coords"], dtype=np.float64)
    semantic = np.asarray(payload["semantic"], dtype=np.int64).copy()
    instance = np.asarray(payload["instance"], dtype=np.int64).copy()

    from category_priors.evaluator import load_ply_xyz

    xyz = load_ply_xyz(ply)
    counts = instance_support(coords, instance, xyz, radius)
    keep_ids = select_instances(mode, counts, semantic, instance, support, tail_ids)

    keep_mask = np.isin(instance, list(keep_ids)) if keep_ids else np.zeros(len(instance), bool)
    semantic_out = np.where(keep_mask, semantic, VOID)
    instance_out = np.where(keep_mask, instance, VOID)

    kept = sorted(keep_ids)
    dropped = sorted({int(v) for v in np.unique(instance[instance >= 0])} - keep_ids)
    scene_sizes = {str(value): counts.get(value, 0) for value in kept}
    return ({"coords": coords, "semantic": semantic_out, "instance": instance_out},
            {"scene": scene, "kept": kept, "dropped": dropped,
             "kept_support": scene_sizes,
             "vertices_kept": int(keep_mask.sum()), "vertices_total": int(len(instance))})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode",
                        choices=("support", "support-large", "class", "class-head", "all"),
                        default="support")
    parser.add_argument("--support", type=int, default=1500)
    parser.add_argument("--strata", type=Path,
                        default=ROOT / "category_priors/evaluation_strata.json")
    parser.add_argument("--radius", type=float, default=0.05)
    args = parser.parse_args()

    from category_priors.taxonomy import load_taxonomy

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]

    tail_ids: set[int] = set()
    if args.mode in ("class", "class-head"):
        strata = json.loads(args.strata.read_text(encoding="utf-8"))
        for name in strata["tail_classes"]["names"]:
            if name.lower() not in canonical:
                raise SystemExit(f"tail class {name!r} is not in the taxonomy")
            tail_ids.add(canonical.index(name.lower()))

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"mode": args.mode, "support_threshold": args.support,
                "tail_classes": sorted(tail_ids), "radius_m": args.radius,
                "scenes": [], "missing": []}
    for scene in scenes:
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file()):
            manifest["missing"].append(scene)
            continue
        arrays, record = build(scene, gt_path, ply, mode=args.mode, support=args.support,
                               tail_ids=tail_ids, radius=args.radius)
        np.savez_compressed(args.output / f"{scene}.npz", **arrays)
        manifest["scenes"].append(record)
        print(f"{scene}: kept {len(record['kept'])} / dropped {len(record['dropped'])}")

    kept_total = sum(len(record["kept"]) for record in manifest["scenes"])
    manifest["kept_instances"] = kept_total
    manifest["dropped_instances"] = sum(len(record["dropped"]) for record in manifest["scenes"])
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(json.dumps({"output": str(args.output), "kept": kept_total,
                      "scenes": len(manifest["scenes"]), "mode": args.mode,
                      "missing": len(manifest["missing"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
