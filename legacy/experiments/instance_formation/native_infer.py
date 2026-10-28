"""Original PanSt3R v1/v2 inference and explicit full-contribution 3D lifting.

The pretrained model and native 2D postprocessor are unchanged. 3D lifting is
our evaluation adapter, not an upstream PanSt3R 3D instance benchmark result.
"""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from torch.nn import functional as F
from category_priors.instance_formation.data import load_scene_views, camera_from_view, taxonomy
from category_priors.instance_formation.gaussians import GaussianState
from category_priors.instance_formation.panst3r_adapter import load_panst3r_checkpoint
from category_priors.instance_formation.streaming import StreamingMembershipAccumulator
from category_priors.instance_formation.training import move_views
from category_priors.joint_instance.evaluation import FrozenPredictions, save_frozen_predictions, export_scannet200


class ProbabilityLift:
    def __call__(self, state, ids, features, support, embeddings, **kwargs):
        return features.clamp_min(1e-8).log()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstreams", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keyframes", type=int, default=20)
    parser.add_argument("--long-side", type=int, default=512)
    parser.add_argument("--pixel-stride", type=int, default=1)
    parser.add_argument("--mesh-mapping", type=Path)
    args = parser.parse_args()
    if args.keyframes < 2:
        parser.error("The native MUSt3R memory requires at least two keyframes")
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_panst3r_checkpoint(args.pretrained, panst3r_root=args.upstreams / "panst3r",
                                    must3r_root=args.upstreams / "must3r", device=args.device).eval()
    classes = taxonomy()["class_names"]
    model.set_vocab(classes, device=args.device)
    views, meta = load_scene_views(args.scene, long_side=args.long_side, annotations=False)
    if len(views) < 2:
        raise ValueError("Native PanSt3R inference requires at least two scene views")
    views = move_views(views, args.device)
    shape = torch.stack([view["true_shape"] for view in views])
    with torch.no_grad():
        _, prediction = model.forward_inference_multi_ar(
            [view["img"] for view in views], shape, classes,
            num_keyframes=min(args.keyframes, len(views)), max_bs=1, outdevice="cpu", amp=False)
        from panst3r.engine import panoptic_inference_v1, panoptic_inference_v2, panoptic_inference_qubo
        label_mode = model.panoptic_decoder.label_mode
        postprocess_mode = model.postprocess_default
        postprocess = {"standard_v1": panoptic_inference_v1, "standard_v2": panoptic_inference_v2,
                       "qubo": panoptic_inference_qubo}[postprocess_mode]
        native = postprocess(prediction["pred_logits"], prediction["pred_masks"], shape.cpu(),
                             label_mode=label_mode, device="cpu", multi_ar=True)[0]
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    state = GaussianState.from_ply(meta["gaussian_ply"], device=args.device)
    Q = prediction["pred_logits"].shape[1]
    accumulation = StreamingMembershipAccumulator(len(state.means), Q + 1)
    segments = native["segments_info"]
    with torch.no_grad():
        for index, view in enumerate(views):
            pan, confidence = native["pan"][index], native["conf"][index]
            owner = torch.zeros_like(pan, dtype=torch.long)
            for segment in segments:
                owner[pan == segment["id"]] = segment["query_id"] + 1
            confidence = torch.where(owner > 0, confidence, 0.)
            probabilities = F.one_hot(owner, Q + 1).float() * confidence[..., None]
            probabilities[..., 0] += 1 - confidence
            accumulation.add_view(state, camera_from_view(view), probabilities.permute(2, 0, 1).to(args.device),
                                  pixel_stride=args.pixel_stride)
            np.savez_compressed(args.output / f"view-{view['frame_index']:06d}.npz",
                                instance_ids=owner.numpy(), confidence=confidence.numpy())
        result = accumulation.decode(state, ProbabilityLift(), torch.empty(Q, 1, device=args.device),
                                     prediction["pred_logits"].to(args.device),
                                     unobserved="unknown", label_mode=label_mode)
    frozen = FrozenPredictions(result.owners, result.class_ids, result.instance_scores,
                               meta["scene_id"], meta["physical_scene_id"])
    save_frozen_predictions(frozen, args.output / f"{meta['scene_id']}.npz")
    if args.mesh_mapping:
        export_scannet200(frozen, args.output / "scannet200", label_ids=taxonomy()["label_ids"],
                          point_indices=np.load(args.mesh_mapping))
    (args.output / "run.json").write_text(json.dumps(dict(
        method="native_panst3r_2d_plus_project_full_contribution_lift", label_mode=label_mode,
        postprocess=postprocess_mode,
        pretrained=str(args.pretrained), keyframes=min(args.keyframes, len(views)),
        scene_id=meta["scene_id"], all_view_count=len(views),
        observed_gaussians=result.observed_gaussians), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
