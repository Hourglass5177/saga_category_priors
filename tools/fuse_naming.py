"""Fuse CLIP naming with the category size prior, without touching the instances.

Fusion is per instance and only rewrites the class, never the members:

    score = w * z(clip cosine) + (1 - w) * z(geometric log-likelihood)

``z`` standardises each vector across the candidate classes within that instance,
because a cosine difference and a log-likelihood have no common scale.

The score written to ``instances[*]["score"]`` is the softmax probability of the
chosen class, in (0, 1].  The earlier implementation wrote
``exp(fused.max() - fused.max()) == 1.0`` for every instance, which made the
stored confidence useless for AP.

Every output directory also gets a ``manifest.json`` recording where the class
names came from.  The 2026-11-15 audit found that ``all70`` mixed a CLIP-named
dev26 with a fused-named ext44 and nothing in the files said so; the manifest and
the per-instance ``naming`` tag are there to make that class of mistake visible.

    python tools/fuse_naming.py --naming ../outputs/naming_clip_all26.json \
        --predictions ../outputs/fused_all26 --scenes ../scenes_small.json \
        --xyz-root <saga-root> --priors configs/baseline/metric-priors-train-v2.json \
        --weight 0.5 --out ../outputs/naming_fused_w50
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)

from category_priors.class_posterior import ALIAS  # canonical name -> prior name


def git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def standardise(vector: np.ndarray) -> np.ndarray:
    spread = float(vector.std())
    return (vector - vector.mean()) / (spread if spread > 1e-8 else 1.0)


def softmax_prob(vector: np.ndarray) -> np.ndarray:
    """Numerically stable softmax; the stored confidence is its max entry."""
    vector = np.asarray(vector, dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise ValueError("non-finite fused scores")
    shifted = np.exp(vector - vector.max())
    return shifted / max(float(shifted.sum()), 1e-12)


def select_scores(row: dict, prior_names: list[str] | set[str]
                  ) -> tuple[list[str], list[str], np.ndarray] | None:
    """Return (CLIP names, prior names via ALIAS, scores) for one row.

    The CLIP taxonomy uses ``phone/socket/switch/sofa/painting`` while the size
    priors use ``telephone/power outlet/light switch/couch/picture``.  Filtering
    CLIP names against prior names without applying ``ALIAS`` silently dropped
    those five classes (0/266 phone in the 2026-11-16 audit).  We keep the full
    CLIP vector for weight=1 and map names to prior vocabulary for geometry.
    """
    names = [str(name) for name in row.get("classes") or []]
    scores = row.get("scores")
    if not names or scores is None:
        return None
    if len(names) != len(scores):
        raise ValueError(
            f"{row.get('scene')}#{row.get('instance')}: "
            f"{len(names)} class names but {len(scores)} scores")
    mapped = [str(ALIAS.get(name.lower(), name.lower())) for name in names]
    return names, mapped, np.asarray(scores, dtype=np.float64)


def fuse_instance(classes: list[str], clip_scores: np.ndarray,
                  geometry: np.ndarray, weight: float) -> tuple[str, float]:
    """Return (class name, softmax confidence) for one instance."""
    if not (len(classes) == len(clip_scores) == len(geometry)):
        raise ValueError(
            f"fusion vectors disagree: {len(classes)} classes, "
            f"{len(clip_scores)} clip scores, {len(geometry)} geometry scores")
    fused = weight * standardise(clip_scores) + (1.0 - weight) * standardise(geometry)
    chosen = int(np.argmax(fused))
    return classes[chosen], round(float(softmax_prob(fused)[chosen]), 4)


def principal_dims(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.zeros(3)
    centred = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ axes.T
    return np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--naming", type=Path, required=True,
                        help="clip_name.py output produced with --save-scores")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--weight", type=float, default=0.5,
                        help="1.0 = pure CLIP, 0.0 = pure size prior")
    parser.add_argument("--min-members", type=int, default=30,
                        help="instances with fewer Gaussians are left unchanged")
    parser.add_argument("--naming-tag", default=None,
                        help="value written to instances[*]['naming']; default is "
                             "'clip' at weight 1.0 and 'clip+prior' otherwise")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not 0.0 <= args.weight <= 1.0:
        parser.error("--weight must be in [0, 1]")
    if args.out.resolve() == args.predictions.resolve():
        parser.error("--out must differ from --predictions; never rewrite a source in place")

    from category_priors.class_posterior import gaussian_logpdf, load_fusion_priors
    from category_priors.evaluator import load_ply_xyz

    naming = json.loads(args.naming.read_text(encoding="utf-8"))
    rows = naming.get("rows") if isinstance(naming, dict) else None
    if not rows:
        parser.error(f"{args.naming} has no 'rows'")
    priors = load_fusion_priors(args.priors)
    prior_names = [str(name).lower() for name in priors.names]
    tag = args.naming_tag or ("clip" if args.weight == 1.0 else "clip+prior")

    by_scene: dict[str, dict[int, tuple[list[str], list[str], np.ndarray]]] = {}
    skipped_rows = 0
    for row in rows:
        parsed = select_scores(row, prior_names)
        if parsed is None:
            skipped_rows += 1
            continue
        by_scene.setdefault(row["scene"], {})[int(row["instance"])] = parsed

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if not isinstance(scenes, list) or not all(isinstance(s, str) for s in scenes):
        parser.error('--scenes must contain a string list under "scenes"')

    renamed = 0
    skipped_small = 0
    missing_predictions = []
    skipped_no_naming = []
    written = []
    for scene in scenes:
        scene_rows = by_scene.get(scene)
        if not scene_rows:
            skipped_no_naming.append(scene)
            continue
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            missing_predictions.append(scene)
            continue
        payload = json.loads(source.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / "output_models/point_cloud/"
                                                     "iteration_30000/scene_point_cloud.ply")
        for key, entry in payload.get("instances", {}).items():
            instance = int(key)
            parsed = scene_rows.get(instance)
            if parsed is None:
                continue
            members = np.flatnonzero(labels == instance)
            if len(members) < args.min_members:
                skipped_small += 1
                continue
            classes, mapped, clip_scores = parsed
            if args.weight == 1.0:
                # Pure CLIP: argmax over the complete CLIP table.  Do not filter
                # by prior vocabulary; that is what dropped phone/socket/switch/
                # sofa/painting in the audited run.
                class_name, confidence = fuse_instance(
                    classes, clip_scores, np.zeros_like(clip_scores), 1.0)
            else:
                kept = [index for index, name in enumerate(mapped)
                        if name in prior_names]
                if not kept:
                    skipped_small += 1
                    continue
                classes = [classes[index] for index in kept]
                mapped = [mapped[index] for index in kept]
                clip_scores = clip_scores[kept]
                dims = principal_dims(xyz[members])
                log_dims = np.log(np.maximum(dims, 1e-4))
                full = gaussian_logpdf(log_dims, priors.mean, priors.covariance)
                geometry = np.asarray([full[prior_names.index(name)]
                                       for name in mapped], dtype=np.float64)
                class_name, confidence = fuse_instance(classes, clip_scores, geometry,
                                                        args.weight)
            entry["class"] = class_name
            entry["score"] = confidence
            entry["naming"] = tag
            renamed += 1
        target = args.out / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        written.append(scene)

    manifest = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_head": git_head(),
        "naming": str(args.naming),
        "predictions": str(args.predictions),
        "scenes_file": str(args.scenes),
        "xyz_root": str(args.xyz_root),
        "priors": str(args.priors),
        "weight": args.weight,
        "naming_tag": tag,
        "min_members": args.min_members,
        "instances_renamed": renamed,
        "scenes_requested": len(scenes),
        "scenes_written": len(written),
        "scenes_without_naming": len(skipped_no_naming),
        "scenes_missing_prediction": missing_predictions,
        "rows_without_scores": skipped_rows,
        "instances_below_min_members": skipped_small,
        "argv": sys.argv,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in (
        "instances_renamed", "scenes_written", "scenes_without_naming",
        "scenes_missing_prediction", "rows_without_scores",
        "instances_below_min_members", "naming_tag", "weight")},
        ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
