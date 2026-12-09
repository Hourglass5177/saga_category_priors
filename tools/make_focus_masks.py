"""Per-frame focus masks for focus densification (plan v5; GPU, render only).

For every view of a scene: the union of the GroundingDINO+SAM masks whose class is in the
GT-free small-object channel (``category_priors.gvote.small_channel_classes``: classes
whose prior mean diagonal is <= 0.886 m). With ``--size-check prior`` a mask is kept only
when its metric size (box diagonal in pixels x median depth of its strongest Gaussians /
focal length, rendered from the current R0 model) is within [d / tau, d * tau] of the class
prior diagonal d (``tools/mask_lift_probe.metric_size_ok``, the same check as the zoom
experiment); ``--size-check off`` keeps every channel mask.

Output: ``<output>/<scene>.npz`` (``category_priors.focus_densify.save_focus_masks``, key =
image name, masks at the pipeline's mask resolution) and ``<output>/summary.json``.

    python tools/make_focus_masks.py --saga-root <run>/saga_root --work <run>/work \
        --scenes dev.json --sh-degree 3 --size-check prior --output <v5>/focus/prior
"""
from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def scene_masks(scene: str, args, saga20, channel, priors) -> tuple[dict, dict]:
    import torch

    from arguments import ModelParams, PipelineParams
    from category_priors.focus_densify import save_focus_masks
    from category_priors.semantic_voting import load_mask_and_labels
    from gaussian_renderer import render_with_max_contributor
    from postprocess import DEFAULT_CLASSES, _load_cameras
    from scene.gaussian_model import GaussianModel
    from tools.mask_lift_probe import class_of_label, metric_size_ok

    base = args.saga_root / scene
    masks_dir = args.work / scene / "masks"
    temporary = None
    if not masks_dir.is_dir() and (args.work / scene / "masks.tar.zst").is_file():
        from tools.with_masks import resolve_masks

        command, temporary = resolve_masks(["--masks-path", str(masks_dir)], args.scratch)
        masks_dir = Path(command[1])
    try:
        parser = ArgumentParser()
        ModelParams(parser), PipelineParams(parser)
        parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
        run_args = parser.parse_args([
            "--sh_degree", str(args.sh_degree),
            "--images_path", str(base / "fastRecon/dense/sparse/0/images"),
            "--sparse_path", str(base / "fastRecon/dense/sparse/0"),
            "--point_cloud_path", str(base / PLY),
            "--masks_path", str(masks_dir),
            "--labels_path", str(args.work / scene / "labels"),
        ])
        gs_model = GaussianModel(args.sh_degree)
        gs_model.load_ply(run_args.point_cloud_path)
        xyz = gs_model.get_xyz.detach().cpu().numpy()
        count = len(xyz)
        classes_32 = tuple(DEFAULT_CLASSES)
        bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
        result, seen, kept = {}, Counter(), Counter()
        area = []
        for camera in _load_cameras(run_args):
            loaded = load_mask_and_labels(run_args, camera)
            if loaded is None:
                continue
            masks, labels = loaded
            chosen = [(i, class_of_label(int(l), classes_32, saga20))
                      for i, l in enumerate(labels.tolist())]
            chosen = [(i, name) for i, name in chosen if name in channel]
            if not chosen:
                continue
            union = torch.zeros(masks.shape[-2:], dtype=torch.bool)
            valid = safe = None
            if priors is not None:
                with torch.no_grad():
                    render = render_with_max_contributor(camera, gs_model, run_args, bg)
                contributor = render["max_contributor"].detach().cpu().long()
                valid = (contributor >= 0) & (contributor < count) & \
                    (render["max_contribute"].detach().cpu() > 0)
                safe = contributor.clamp(0, count - 1)
                del render
            for i, name in chosen:
                seen[name] += 1
                if priors is None or metric_size_ok(masks[i], valid, safe, xyz, camera,
                                                    priors, name):
                    kept[name] += 1
                    union |= masks[i]
            if bool(union.any()):
                result[camera.image_name] = union.numpy()
                area.append(float(union.float().mean()))
        args.output.mkdir(parents=True, exist_ok=True)
        save_focus_masks(args.output / f"{scene}.npz", result)
        del gs_model
        torch.cuda.empty_cache()
        stats = {"frames": len(result), "masks_seen": dict(seen), "masks_kept": dict(kept),
                 "mean_area_frac": round(float(np.mean(area)), 5) if area else 0.0}
        return result, stats
    finally:
        if temporary is not None:
            temporary.cleanup()


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--sh-degree", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size-check", choices=("off", "prior"), default="prior")
    parser.add_argument("--prior-path", type=Path, default=None)
    parser.add_argument("--tau", type=float, default=3.0)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/focus-masks"))
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.gvote import small_channel_classes
    from category_priors.size_prior import DEFAULT_PRIOR_PATH, PriorTable
    from category_priors.taxonomy import load_taxonomy

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    prior_path = args.prior_path or Path(DEFAULT_PRIOR_PATH)
    true_prior = PriorTable(prior_path, tuple(saga20), "prior", 0, gate="range", tau=args.tau)
    channel = small_channel_classes(true_prior, saga20,
                                    load_evaluation_strata().small_diagonal_threshold_m)
    priors = true_prior if args.size_check == "prior" else None
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if args.only:
        scenes = [s for s in scenes if s in set(args.only)]
    summary = {"channel": channel, "options": {k: str(v) for k, v in vars(args).items()},
               "scenes": {}}
    for scene in scenes:
        _, stats = scene_masks(scene, args, saga20, channel, priors)
        summary["scenes"][scene] = stats
        print(f"{scene}: {stats}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
