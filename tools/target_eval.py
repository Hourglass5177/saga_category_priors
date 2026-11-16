"""Evaluate the eight small-object classes separately, and say *why* an instance was missed.

``probe_report.py`` answers "did anything hit this GT instance" per support bucket, but it
averages every class together and does not distinguish a missed instance from one that a
larger prediction swallowed.  The small-object study needs both: failure modes differ by
class (a book on a shelf is not a cup on a table), and the dominant low-support failure is
absorption by a large prediction rather than an empty region.  This tool therefore classifies
every evaluable GT instance of the chosen classes as hit / absorbed / missed, reports the
per-class and per-bucket breakdown, and keeps two whole-scene guardrails (precision over all
predictions and recall of large instances) so a tail gain cannot hide damage elsewhere.

Geometry follows the other evaluation tools exactly: the KD-tree is built on the GT vertices
and queried with the Gaussians, so a Gaussian inherits the instance of its nearest vertex
within ``--radius`` (default 5 cm).  A GT instance is evaluable only when at least one of its
vertices carries a class from the taxonomy; instances made purely of ``semantic == -1``
vertices are out-of-vocabulary void and never enter the target denominators ("never
evaluable").  The two guardrails deliberately follow ``probe_report.py`` instead: every
predicted instance counts, it is correct when it reaches *any* GT instance (1-based ScanNet
id, void regions included), and large recall is measured over every GT instance with at least
5000 Gaussians, not only the target classes.

    python tools/target_eval.py --predictions outputs/full/a0 --gt outputs/gt \
        --saga-root /path/to/scannet-saga --scenes scenes71.json \
        --output scratch/B/target_eval_a0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")
LARGE_SUPPORT = 5000


@dataclass(frozen=True)
class SceneMasks:
    """One scene reduced to per-Gaussian label arrays.

    ``gt_labels`` keeps ScanNet's 1-based instance ids (0 or negative means "no instance",
    because ScanNet stores ``objectId + 1``); ``pred_labels`` uses -1 for background.  The
    vertex-level class cannot be recovered from the mapped labels alone, so ``gt_classes``
    must list *every* GT instance id, including instances that no Gaussian mapped to
    (support 0) and out-of-vocabulary ones (``None``), because that classification lives in
    the vertex arrays and is lost once only the mapped instance ids survive.
    """

    scene: str
    gt_labels: np.ndarray
    gt_classes: Mapping[int, str | None]
    pred_labels: np.ndarray
    pred_classes: Mapping[int, str] | None = None


def _bucket_defs(support: int) -> tuple[tuple[str, int, int | None], ...]:
    """Return the three fixed support buckets, named after the active boundary.

    ``--support`` only moves the small/large boundary; the 5000 boundary is part of the
    definition of a large object and stays fixed.
    """
    return (
        (f"<{support}", 0, support),
        (f"{support}-{LARGE_SUPPORT}", support, LARGE_SUPPORT),
        (f">={LARGE_SUPPORT}", LARGE_SUPPORT, None),
    )


def _bucket_for(size: int, buckets: Sequence[tuple[str, int, int | None]]) -> str:
    for name, low, high in buckets:
        if low <= size and (high is None or size < high):
            return name
    raise ValueError(f"support {size} falls outside the buckets")


def _counters() -> dict[str, int]:
    return {"gt": 0, "hit": 0, "absorbed": 0, "missed": 0}


CLASS_ALIAS = {"socket": "power outlet", "switch": "light switch", "phone": "telephone",
               "sofa": "couch", "painting": "picture"}


def _same_class(truth: str | None, predicted: str | None) -> bool:
    """Compare two canonical names, tolerating the aliases the taxonomy uses."""
    from category_priors.taxonomy import normalize_label

    left = CLASS_ALIAS.get(normalize_label(truth or ""), normalize_label(truth or ""))
    right = CLASS_ALIAS.get(normalize_label(predicted or ""), normalize_label(predicted or ""))
    return bool(left) and left == right


def summarise(
    scenes: Sequence[SceneMasks],
    classes: Sequence[str],
    support: int = 1500,
    iou: float = 0.25,
    absorbed_fraction: float = 0.5,
    formation: bool = False,
    formation_purity: float = 0.5,
    class_aware: bool = False,
) -> dict:
    """Count hit / absorbed / missed per target class and support bucket.

    This is the pure core of the tool, separated from file I/O so the accounting can be
    tested on synthetic label arrays.  Matching is class-agnostic, exactly like
    ``probe_report.py``: a prediction hits a GT instance when their intersection over union
    in the Gaussian domain reaches ``iou``.  A GT instance without a hit is "absorbed" when
    one predicted instance still covers at least ``absorbed_fraction`` of its Gaussians, and
    "missed" otherwise.  Void GT instances (``gt_classes[id] is None``) are skipped for the
    target table; they still take part in the whole-scene guardrail (precision and large
    recall), which is why a target class with no predictions still has a denominator.
    """
    target_classes = tuple(dict.fromkeys(classes))
    if not target_classes:
        raise ValueError("at least one target class is required")
    if support <= 0 or support >= LARGE_SUPPORT:
        raise ValueError(f"support must be in (0, {LARGE_SUPPORT})")
    if not 0.0 <= iou <= 1.0:
        raise ValueError("iou must be in [0, 1]")
    if not 0.0 < absorbed_fraction <= 1.0:
        raise ValueError("absorbed_fraction must be in (0, 1]")

    buckets = _bucket_defs(support)
    bucket_rows = {name: _counters() for name, _, _ in buckets}
    per_class = {
        name: {"gt": 0, "small": 0, "small_hit": 0, "hit": 0, "absorbed": 0,
               "missed": 0, "recall": 0.0}
        for name in target_classes
    }
    if class_aware:
        # A strict hit means the instance is right *and* its class is right. The extra
        # counter ``iou_ok_class_wrong`` separates "not segmented" from "segmented but
        # misnamed" -- the only place a category prior can show up in an end-to-end number.
        for bucket in bucket_rows.values():
            bucket["strict_hit"] = 0
            bucket["iou_ok_class_wrong"] = 0
        for record in per_class.values():
            record["strict_hit"] = 0
            record["iou_ok_class_wrong"] = 0
    if formation:
        # "Formed" answers a different question than "hit": is there a prediction that is
        # *mostly this object*, even if it only covers part of it? A long-tail object can be
        # formed but not yet accurate, and that is the state the clustering experiment is
        # trying to reach, so it gets its own counter instead of being read off IoU.
        for bucket in bucket_rows.values():
            bucket["formed"] = 0
        for record in per_class.values():
            record["formed"] = 0
    predicted_total = 0
    predicted_matched = 0
    large_total = 0
    large_hit = 0
    scenes_used = [scene.scene for scene in scenes]

    for scene in scenes:
        gt_labels = np.asarray(scene.gt_labels, dtype=np.int64).reshape(-1)
        pred_labels = np.asarray(scene.pred_labels, dtype=np.int64).reshape(-1)
        if gt_labels.shape != pred_labels.shape:
            raise ValueError(
                f"{scene.scene}: gt/pred label length mismatch "
                f"({len(gt_labels)} vs {len(pred_labels)})"
            )

        # Instance ids are 1-based; id 0 is ScanNet's background/unlabelled value.
        gt_ids = np.asarray(
            sorted(int(value) for value in scene.gt_classes if int(value) > 0),
            dtype=np.int64,
        )
        support_per_gt = np.zeros(len(gt_ids), dtype=np.int64)
        if gt_ids.size:
            values, counts = np.unique(gt_labels[gt_labels > 0], return_counts=True)
            positions = np.searchsorted(gt_ids, values)
            if np.any(positions >= len(gt_ids)) or np.any(gt_ids[positions] != values):
                missing = sorted(set(int(v) for v in values) - set(int(v) for v in gt_ids))
                raise ValueError(f"{scene.scene}: gt instance(s) missing a class: {missing}")
            support_per_gt[positions] = counts

        pred_mask = pred_labels >= 0
        pred_ids, pred_sizes = np.unique(pred_labels[pred_mask], return_counts=True)
        predicted_total += int(len(pred_ids))

        if gt_ids.size and pred_ids.size:
            valid = (gt_labels > 0) & pred_mask
            gp = np.searchsorted(gt_ids, gt_labels[valid])
            pp = np.searchsorted(pred_ids, pred_labels[valid])
            counts = np.bincount(
                gp * len(pred_ids) + pp, minlength=len(gt_ids) * len(pred_ids)
            ).reshape(len(gt_ids), len(pred_ids))
            union = support_per_gt[:, None] + pred_sizes[None, :] - counts
            iou_matrix = np.divide(
                counts, union, out=np.zeros(union.shape, dtype=np.float64), where=union > 0
            )
            share_matrix = np.divide(
                counts, support_per_gt[:, None],
                out=np.zeros(union.shape, dtype=np.float64), where=support_per_gt[:, None] > 0,
            )
        else:
            iou_matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
            share_matrix = np.zeros_like(iou_matrix)

        if pred_ids.size:
            predicted_matched += int(np.count_nonzero(iou_matrix.max(axis=0) >= iou))

        best_iou = iou_matrix.max(axis=1) if pred_ids.size else np.zeros(len(gt_ids))
        best_share = share_matrix.max(axis=1) if pred_ids.size else np.zeros(len(gt_ids))
        best_pred = iou_matrix.argmax(axis=1) if pred_ids.size else np.zeros(len(gt_ids), dtype=int)
        if class_aware and pred_ids.size:
            # A strict hit means "some prediction has IoU >= threshold AND the right class",
            # not "the best-IoU prediction happens to be named right". The difference matters
            # when the best geometric candidate is misnamed but a second one is correct.
            class_mask = np.zeros(iou_matrix.shape, dtype=bool)
            for column, instance_value in enumerate(pred_ids.tolist()):
                predicted = (scene.pred_classes or {}).get(int(instance_value), "")
                for position, gt_value in enumerate(gt_ids.tolist()):
                    class_mask[position, column] = _same_class(
                        scene.gt_classes.get(gt_value), predicted)
            strict_rows = np.any((iou_matrix >= iou) & class_mask, axis=1)
        else:
            strict_rows = np.zeros(len(gt_ids), dtype=bool)
        if formation and pred_ids.size:
            purity_matrix = np.divide(
                counts, pred_sizes[None, :],
                out=np.zeros(counts.shape, dtype=np.float64), where=pred_sizes[None, :] > 0)
            best_purity = purity_matrix.max(axis=1)
        else:
            best_purity = np.zeros(len(gt_ids))

        # Guardrail: large-instance recall is measured over every GT instance, any class.
        large = support_per_gt >= LARGE_SUPPORT
        large_total += int(np.count_nonzero(large))
        large_hit += int(np.count_nonzero(best_iou[large] >= iou))

        for row, instance_id in enumerate(gt_ids.tolist()):
            class_name = scene.gt_classes.get(instance_id)
            if class_name not in per_class:
                continue
            size = int(support_per_gt[row])
            bucket_name = _bucket_for(size, buckets)
            hit = bool(best_iou[row] >= iou)
            strict = bool(strict_rows[row])
            class_ok = strict or not hit
            absorbed = (not hit) and bool(best_share[row] >= absorbed_fraction)
            missed = not hit and not absorbed

            record = per_class[class_name]
            record["gt"] += 1
            record["small"] += int(size < support)
            record["hit"] += int(hit)
            record["small_hit"] += int(hit and size < support)
            record["absorbed"] += int(absorbed)
            record["missed"] += int(missed)

            bucket = bucket_rows[bucket_name]
            bucket["gt"] += 1
            bucket["hit"] += int(hit)
            bucket["absorbed"] += int(absorbed)
            bucket["missed"] += int(missed)
            if class_aware:
                bucket["strict_hit"] += int(strict)
                bucket["iou_ok_class_wrong"] += int(hit and not class_ok)
                record["strict_hit"] += int(strict)
                record["iou_ok_class_wrong"] += int(hit and not class_ok)
            if formation:
                formed = bool(best_purity[row] >= formation_purity)
                bucket["formed"] += int(formed)
                record["formed"] += int(formed)

    for record in per_class.values():
        record["recall"] = round(record["hit"] / record["gt"], 4) if record["gt"] else 0.0
    for bucket in bucket_rows.values():
        bucket["recall"] = round(bucket["hit"] / bucket["gt"], 4) if bucket["gt"] else 0.0
        if formation:
            bucket["formation"] = (round(bucket["formed"] / bucket["gt"], 4)
                                   if bucket["gt"] else 0.0)

    target_instances = sum(record["gt"] for record in per_class.values())
    target_hit = sum(record["hit"] for record in per_class.values())
    overall = {
        "instances": target_instances,
        "precision": round(predicted_matched / predicted_total, 4) if predicted_total else 0.0,
        "target_recall": round(target_hit / target_instances, 4) if target_instances else 0.0,
        "large_recall": round(large_hit / large_total, 4) if large_total else 0.0,
    }
    if class_aware:
        strict_total = sum(record["strict_hit"] for record in per_class.values())
        overall["strict_hit"] = int(strict_total)
        overall["strict_recall"] = (round(strict_total / target_instances, 4)
                                    if target_instances else 0.0)
        overall["iou_ok_class_wrong"] = sum(record["iou_ok_class_wrong"]
                                            for record in per_class.values())
    if formation:
        formed_total = sum(record["formed"] for record in per_class.values())
        overall["formed"] = int(formed_total)
        overall["formation_rate"] = (round(formed_total / target_instances, 4)
                                     if target_instances else 0.0)
    return {
        "per_class": per_class,
        "buckets": bucket_rows,
        "overall": overall,
        "scenes_used": scenes_used,
    }


def _vertex_instance_classes(
    semantic: np.ndarray, instance: np.ndarray, names: Sequence[str]
) -> dict[int, str | None]:
    """Assign each GT instance the majority class of its labelled vertices.

    The majority is taken over ``semantic >= 0`` vertices only: an instance with a handful of
    labelled vertices and a large unlabelled remainder is still evaluable (the spec requires
    one labelled vertex), and using the mode over all vertices would wrongly call it void.
    Ties are resolved towards the smaller class index by ``np.bincount(...).argmax()``.
    """
    classes: dict[int, str | None] = {}
    for raw_instance in np.unique(instance):
        instance_id = int(raw_instance)
        if instance_id <= 0:
            continue
        labels = semantic[instance == raw_instance]
        labels = labels[labels >= 0]
        if labels.size == 0:
            classes[instance_id] = None
            continue
        if int(labels.max()) >= len(names):
            raise ValueError(
                f"instance {instance_id}: semantic id {int(labels.max())} is outside the taxonomy"
            )
        classes[instance_id] = names[int(np.bincount(labels).argmax())]
    return classes


def _markdown(report: dict) -> str:
    lines = [
        "| class | gt | small | small hit | hit | absorbed | missed | recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    totals = {"gt": 0, "small": 0, "small_hit": 0, "hit": 0, "absorbed": 0, "missed": 0}
    for name, record in report["per_class"].items():
        lines.append(
            f"| {name} | {record['gt']} | {record['small']} | {record['small_hit']} | "
            f"{record['hit']} | {record['absorbed']} | {record['missed']} | "
            f"{100 * record['recall']:.1f}% |"
        )
        for key in totals:
            totals[key] += record[key]
    total_recall = totals["hit"] / totals["gt"] if totals["gt"] else 0.0
    lines.append(
        f"| **total** | **{totals['gt']}** | **{totals['small']}** | **{totals['small_hit']}** | "
        f"**{totals['hit']}** | **{totals['absorbed']}** | **{totals['missed']}** | "
        f"**{100 * total_recall:.1f}%** |"
    )
    lines.extend(["", "| bucket | gt | hit | absorbed | missed | recall |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name, record in report["buckets"].items():
        lines.append(
            f"| {name} | {record['gt']} | {record['hit']} | {record['absorbed']} | "
            f"{record['missed']} | {100 * record['recall']:.1f}% |"
        )
    overall = report["overall"]
    lines.extend([
        "",
        f"Guardrails (all classes): precision {100 * overall['precision']:.1f}% over all "
        f"predictions; large recall {100 * overall['large_recall']:.1f}% over GT with "
        f">= {LARGE_SUPPORT} Gaussians.",
        f"Scenes used: {len(report['scenes_used'])}.",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predictions", type=Path, required=True,
                        help="root containing <scene>/output.json prediction folders")
    parser.add_argument("--gt", type=Path, required=True,
                        help="root containing <scene>.npz with coords/semantic/instance")
    parser.add_argument("--saga-root", type=Path, required=True,
                        help="scene root containing "
                             "<scene>/output_models/point_cloud/iteration_30000/"
                             "scene_point_cloud.ply")
    parser.add_argument("--scenes", type=Path, required=True,
                        help='JSON file shaped as {"scenes": ["scene0011_00", ...]}')
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES),
                        help="target canonical class names (default: the eight small-object "
                             "classes)")
    parser.add_argument("--support", type=int, default=1500,
                        help="Gaussian support below which an instance counts as small "
                             "(default: 1500; must be below 5000)")
    parser.add_argument("--iou", type=float, default=0.25,
                        help="IoU threshold used for hit and precision (default: 0.25)")
    parser.add_argument("--radius", type=float, default=0.05,
                        help="maximum Gaussian-to-vertex distance in metres for the mapping "
                             "(default: 0.05)")
    parser.add_argument("--absorbed-fraction", type=float, default=0.5,
                        help="fraction of a GT instance one prediction must cover to count as "
                             "absorption when there is no hit (default: 0.5)")
    parser.add_argument("--class-aware", action="store_true",
                        help="a hit also requires the predicted class to match the GT class")
    parser.add_argument("--formation", action="store_true",
                        help="also report 'formed': a prediction that is mostly this target "
                             "(|GT ∩ pred| / |pred| >= --formation-purity), regardless of IoU")
    parser.add_argument("--formation-purity", type=float, default=0.5,
                        help="purity a prediction needs to count as the target being formed")
    parser.add_argument("--output", type=Path, required=True,
                        help="path of the JSON report to write")
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy, normalize_label

    taxonomy = load_taxonomy()
    names = taxonomy.canonical_classes
    canonical = set(names)
    classes = tuple(dict.fromkeys(normalize_label(value) for value in args.classes))
    unknown = [value for value in classes if value not in canonical]
    if unknown:
        parser.error(f"unknown class(es) {unknown}; choose from {sorted(canonical)}")

    scene_payload = json.loads(args.scenes.read_text(encoding="utf-8"))
    scene_names = scene_payload["scenes"]
    if not isinstance(scene_names, list) or not all(isinstance(v, str) for v in scene_names):
        parser.error('--scenes must contain a string list under the "scenes" key')

    prepared: list[SceneMasks] = []
    skipped: list[str] = []
    for scene in scene_names:
        prediction_path = args.predictions / scene / "output.json"
        gt_path = args.gt / f"{scene}.npz"
        ply_path = (args.saga_root / scene
                    / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        if not (prediction_path.is_file() and gt_path.is_file() and ply_path.is_file()):
            skipped.append(scene)
            continue
        coords, ground = load_ground_truth_npz(gt_path, scene)
        xyz = load_ply_xyz(ply_path)
        distance, nearest = cKDTree(coords).query(
            xyz, k=1, distance_upper_bound=args.radius, workers=-1
        )
        mapped = np.isfinite(distance)
        gt_labels = np.full(len(xyz), -1, dtype=np.int64)
        gt_labels[mapped] = ground.instance[nearest[mapped]]

        payload = json.loads(prediction_path.read_text(encoding="utf-8"))
        pred_labels = np.asarray(payload["point_labels"], dtype=np.int64).reshape(-1)
        if pred_labels.shape != (len(xyz),):
            raise ValueError(
                f"{scene}: prediction has {len(pred_labels)} labels for {len(xyz)} Gaussians"
            )

        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, names)
        raw_classes = payload.get("instances", {})
        pred_classes = {int(key): str(value.get("class", "")) for key, value in raw_classes.items()}
        prepared.append(SceneMasks(scene, gt_labels, gt_classes, pred_labels, pred_classes))

    if skipped:
        print(f"skipped {len(skipped)} scene(s) with missing inputs: "
              f"{', '.join(skipped[:5])}{' ...' if len(skipped) > 5 else ''}",
              file=sys.stderr)

    report = summarise(
        prepared,
        classes,
        support=args.support,
        iou=args.iou,
        absorbed_fraction=args.absorbed_fraction,
        class_aware=args.class_aware,
        formation=args.formation,
        formation_purity=args.formation_purity,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
