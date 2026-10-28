"""Online generated-shape evidence in the actual shared-query training graph.

GenIA's fitted inner solve is detached. Its candidate mixture, visibility
feedback, original PanSt3R prediction heads and Gaussian member decoder remain
connected to the final panoptic/member losses. Observations exclude annotation
fields; semantic validity is used only by the external training criterion.
"""
from __future__ import annotations

from pathlib import Path
import re

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .feedback import ThreeRoundFeedbackLoop
from .rendering import lift_features, render_sparse_memberships, sample_image_features


_OBSERVATION_FIELDS = {
    "image", "rgb", "K", "intrinsics", "c2w", "pointmap", "pointmap_convention",
    "depth", "depthmap", "depth_map_z", "valid_depth", "observation_weight", "view_id",
}


class _FullPrecisionFit:
    """The fitted renderer owns its precision, independent of decoder AMP."""
    def __init__(self, backend):
        self.backend = backend

    def fit_objects(self, views, member_logits, candidates, **kwargs):
        with torch.autocast(device_type=member_logits.device.type, enabled=False):
            return self.backend.fit_objects(views, member_logits.float(), candidates, **kwargs)


def _sampled_average(values: Tensor, pixels: Tensor, image_shape, size: int):
    """Reduce sampled physical mass without materializing a full Q-channel image."""
    height, width = image_shape
    xy = pixels.to(device=values.device, dtype=torch.float32)
    x = ((xy[:, 0] + .5) * size / width).long().clamp(0, size - 1)
    y = ((xy[:, 1] + .5) * size / height).long().clamp(0, size - 1)
    locations = y * size + x
    sums = values.new_zeros((size * size, values.shape[-1])).index_add(0, locations, values)
    counts = values.new_zeros(size * size).index_add(0, locations, values.new_ones(len(values)))
    field = (sums / counts.clamp_min(1)[:, None]).T.reshape(values.shape[-1], size, size)
    return field, counts.reshape(size, size) > 0


class TrainingFeedback(nn.Module):
    def __init__(self, backend, *, rounds=3, size=64, perturbation_std=0.):
        super().__init__()
        if rounds < 1 or size < 1 or perturbation_std < 0:
            raise ValueError("Feedback rounds/resolution must be positive and perturbation nonnegative")
        self.backend, self.rounds, self.size = backend, rounds, size
        self.perturbation_std = perturbation_std
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))

    def _low_logits(self, model, result):
        perception = result["perception"]
        visual = torch.stack(model.decode_masks(perception, size=(self.size, self.size)), 1)
        if "rendered_memberships" not in result:
            return visual
        output, start = [], 0
        for index, pixels in enumerate(result["pixels"]):
            end = start + len(pixels)
            probabilities = result["rendered_memberships"][start:end].float()
            # Unexplained Gaussian mass and residual transmittance form the
            # independent unknown channel. All Q objects still compete.
            unknown = probabilities[:, :1] + result["rays"].residual[start:end, None].to(probabilities)
            mass = torch.cat((unknown, probabilities[:, 1:]), -1)
            field, observed = _sampled_average(mass, pixels, perception["view_shapes"][index], self.size)
            relative = field[1:].clamp_min(1e-8).log() - field[:1].clamp_min(1e-8).log()
            output.append(torch.where(observed[None], relative.to(visual), visual[:, index]))
            start = end
        return torch.stack(output, 1)

    @staticmethod
    def _candidates(model, perception):
        if model.conditioner is None:
            return None
        candidates = model.conditioner.retrieve_candidates(perception["prior_evidence"], device="cpu")
        return {key: value[0] if isinstance(value, Tensor) else value for key, value in candidates.items()}

    def forward(self, model, result, views, state=None):
        current = dict(result)
        current["perception"] = dict(result["perception"])
        initial_auxiliary = result["perception"].get("aux_outputs")
        # Only final-round image masks are supervised. Pixel features and the
        # original shared-query graph remain available for differentiable reuse.
        current["perception"].pop("pred_masks", None)
        current["perception"].pop("aux_outputs", None)
        observations = [{key: value for key, value in view.items() if key in _OBSERVATION_FIELDS}
                        for view in views]
        last_logits = self._low_logits(model, current)
        if model.training and self.perturbation_std:
            noise = torch.randn_like(last_logits)
            noise = F.avg_pool2d(noise.flatten(0, 1)[:, None], 3, stride=1, padding=1)
            last_logits = last_logits + self.perturbation_std * noise.reshape_as(last_logits)
        gaussian_delta = result.get("shape_evidence")

        def candidates(iteration, logits, previous):
            return self._candidates(model, current["perception"])

        def update_members(iteration, update, evidence):
            nonlocal current, last_logits, gaussian_delta
            delta = update.member_logits - last_logits
            refreshed = model.refresh_queries(current["perception"], update.query_feedback)
            previous_delta = current["perception"].get("feedback_mask_delta")
            refreshed["feedback_mask_delta"] = delta if previous_delta is None else previous_delta + delta
            current["perception"] = refreshed
            if state is not None:
                sampled = [sample_image_features(delta[:, index], pixels, width, height)
                           for index, (pixels, (height, width)) in enumerate(
                               zip(current["pixels"], refreshed["view_shapes"]))]
                ids, lifted, _ = lift_features(current["rays"], torch.cat(sampled), len(state.means))
                gaussian_delta = lifted if gaussian_delta is None else gaussian_delta + lifted
                prediction = model.refresh_memberships(refreshed, current["membership"], state,
                                                        shape_evidence=gaussian_delta)
                current["membership"] = prediction
                current["rendered_memberships"] = render_sparse_memberships(
                    current["rays"], prediction.gaussian_ids, prediction.probabilities)
                # Native geometry training gathers this compact residual by ID
                # and renders it with its differentiable physical renderer.
                refreshed["feedback_gaussian_ids"] = ids
                refreshed["feedback_shape_evidence"] = gaussian_delta
            last_logits = self._low_logits(model, current)
            return {"member_logits": last_logits}

        loop = ThreeRoundFeedbackLoop(_FullPrecisionFit(self.backend), model.feedback, num_rounds=self.rounds)
        config = getattr(self.backend, "config", None)
        original_output = getattr(config, "output_dir", None)
        self.calls.add_(1)
        if original_output is not None:
            scene = re.sub(r"[^A-Za-z0-9_.-]", "_", str(views[0].get("scene_id", "scene")))
            config.output_dir = str(Path(original_output) / scene / f"train-call-{int(self.calls):08d}")
        try:
            trace = loop.run(observations, last_logits, member_callback=update_members,
                             candidate_callback=candidates)
        finally:
            if original_output is not None:
                config.output_dir = original_output
        current["perception"]["pred_masks"] = model.decode_masks(current["perception"])
        if initial_auxiliary is not None:
            current["perception"]["aux_outputs"] = initial_auxiliary
        current["feedback"] = trace
        return current
