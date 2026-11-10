"""Fuse CLIP naming with the category size prior, without touching the instances.

The pipeline now has a naming source that actually works (multi-view CLIP, 107/181 instances
correct in 26 scenes, against 29/181 for the trained semantic head). The teacher's original
question was whether the *size prior* adds anything on top. It could not be answered while the
naming input was at 16%; at 59% it can.

Fusion is per instance and only rewrites the class, never the members:

    score = w * z(clip cosine) + (1 - w) * z(geometric log-likelihood)

``z`` standardises each vector across the 32 classes within that instance, because a cosine
difference and a log-likelihood have no common scale.

    python tools/fuse_naming.py --naming ../outputs/naming_clip_all26.json \
        --predictions ../outputs/fused_all26 --scenes ../scenes_small.json \
        --xyz-root <saga-root> --priors configs/baseline/metric-priors-train-v2.json \
        --weight 0.5 --out ../outputs/naming_fused_w50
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

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def standardise(vector: np.ndarray) -> np.ndarray:
    spread = float(vector.std())
    return (vector - vector.mean()) / (spread if spread > 1e-8 else 1.0)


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
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.class_posterior import gaussian_logpdf, load_fusion_priors
    from category_priors.evaluator import load_ply_xyz

    naming = json.loads(args.naming.read_text(encoding="utf-8"))
    priors = load_fusion_priors(args.priors)
    candidates = list(priors.candidates)
    # rows for instances with no visible view carry no class list, so find a real one
    template = next(row for row in naming["rows"] if row.get("classes") and row.get("scores"))
    positions = [i for i, name in enumerate(template["classes"]) if name in candidates]
    classes = [template["classes"][i] for i in positions]

    by_scene: dict[str, dict[int, list[float]]] = {}
    for row in naming["rows"]:
        if row.get("scores") is None:
            continue
        by_scene.setdefault(row["scene"], {})[int(row["instance"])] = row["scores"]

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    changed = 0
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        payload = json.loads(source.read_text())
        labels = np.asarray(payload["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / "output_models/point_cloud/"
                                                     "iteration_30000/scene_point_cloud.ply")
        for key, entry in payload.get("instances", {}).items():
            instance = int(key)
            scores = by_scene.get(scene, {}).get(instance)
            if scores is None:
                continue
            members = np.flatnonzero(labels == instance)
            if len(members) < 30:
                continue
            dims = principal_dims(xyz[members])
            log_dims = np.log(np.maximum(dims, 1e-4))
            # align the two score vectors by class NAME: the prior covers fewer classes than
            # the CLIP text table, so positional indexing silently mismatched them
            full = gaussian_logpdf(log_dims, priors.mean, priors.covariance)
            prior_names = [str(name).lower() for name in priors.names]
            selected = [classes[i] for i in positions]
            geometry = np.asarray([full[prior_names.index(name.lower())] if name.lower() in prior_names
                                   else float(full.min()) for name in selected])
            clip_scores = np.asarray([scores[i] for i in positions], dtype=np.float64)
            fused = args.weight * standardise(clip_scores) + (1.0 - args.weight) * standardise(geometry)
            entry["class"] = classes[int(np.argmax(fused))]
            entry["score"] = round(float(np.exp(fused.max() - fused.max())), 4)
            entry["naming"] = "clip+prior" if args.weight < 1.0 else "clip"
            changed += 1
        target = args.out / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"instances_renamed": changed, "weight": args.weight}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
