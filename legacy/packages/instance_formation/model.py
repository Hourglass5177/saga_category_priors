"""Shared visual queries, class/shape conditions and full-scene membership."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import camera_from_view
from .rendering import (GaussianRenderer, concatenate_rays, lift_features,
                        sample_image_features, render_sparse_memberships, pixel_grid)


class GaussianMembershipDecoder(nn.Module):
    """Original PanSt3R mask embeddings plus learnable geometric evidence.

    Foreground logits retain the upstream mask-feature dot product. Geometry
    supplies a residual and an explicit unexplained channel, without a fixed
    object candidate domain or permanent initial owner.
    """
    def __init__(self, mask_dim=384, geometry_dim=64):
        super().__init__()
        self.geometry = nn.Sequential(nn.Linear(7, geometry_dim), nn.GELU(),
                                      nn.Linear(geometry_dim, mask_dim))
        nn.init.zeros_(self.geometry[-1].weight)
        nn.init.zeros_(self.geometry[-1].bias)
        self.unexplained = nn.Linear(mask_dim + 1, 1)
        nn.init.zeros_(self.unexplained.weight)
        nn.init.zeros_(self.unexplained.bias)
        self.evidence_scale = nn.Parameter(torch.ones(()))

    def forward(self, state, gaussian_ids, features, support, mask_embeddings,
                *, shape_evidence=None, chunk_size=16384, scene_statistics=None):
        if scene_statistics is None:
            center = state.means.detach().mean(0)
            extent = (state.means.detach() - center).square().sum(-1).mean().sqrt().clamp_min(1e-4)
        else:
            center, extent = scene_statistics
        chunks = []
        for begin in range(0, len(gaussian_ids), chunk_size):
            sl = slice(begin, begin + chunk_size)
            ids = gaussian_ids[sl]
            geometry = torch.cat(((state.means[ids] - center) / extent,
                                  state.log_scales[ids] - extent.log(),
                                  state.opacities[ids, None]), -1)
            fused = features[sl] + self.geometry(geometry).to(features)
            objects = fused @ mask_embeddings.T.to(fused)
            if shape_evidence is not None:
                objects = objects + self.evidence_scale * shape_evidence[sl].to(objects)
            unknown = self.unexplained(torch.cat((fused, support[sl, None].log1p().to(fused)), -1))
            chunks.append(torch.cat((unknown, objects), -1))
        return torch.cat(chunks)


@dataclass
class MembershipPrediction:
    gaussian_ids: Tensor
    logits: Tensor
    class_logits: Tensor
    queries: Tensor
    support: Tensor
    features: Tensor | None = None

    @property
    def probabilities(self):
        return self.logits.softmax(-1)

    def sparse_topk(self, k=4):
        probabilities, owners = self.probabilities.topk(min(k, self.logits.shape[-1]), -1)
        return dict(gaussian_ids=self.gaussian_ids, owners=owners, probabilities=probabilities)


class InstanceFormationModel(nn.Module):
    def __init__(self, perception: nn.Module, *, mask_dim=384, conditioner=None):
        super().__init__()
        self.perception = perception
        self.membership = GaussianMembershipDecoder(mask_dim)
        self.conditioner = conditioner
        self.renderer = GaussianRenderer()
        from .feedback import VisibilityAwareFeedback
        self.feedback = VisibilityAwareFeedback(query_dim=getattr(perception, "query_dim", mask_dim))
        self.feedback_refinement = None

    def query_conditioner(self, queries, class_logits, layer_index):
        """PanSt3R hook, retaining the v1 no-object logit outside the prior."""
        if self.conditioner is None:
            return torch.zeros_like(queries)
        if self.perception.backbone.panoptic_decoder.label_mode == "softmax":
            class_logits = class_logits[..., :-1]
        return self.conditioner(queries, class_logits, layer_index)

    def conditioned_mask_embeddings(self, perception):
        """Cache the query/category/shape residual in the shared mask basis.

        The resulting feature dot product equals the original mask head plus
        gated prior evidence. ``raw_mask_embeddings`` prevents repeated calls
        from adding that residual twice. Streamed inference uses this same path.
        """
        raw = perception.setdefault("raw_mask_embeddings", perception["mask_embeddings"])
        if self.conditioner is None:
            perception["mask_embeddings"] = raw
            return raw
        if "prior_evidence" not in perception:
            logits = perception["pred_logits"]
            if perception.get("label_mode", "sigmoid") == "softmax":
                logits = logits[..., :-1]
            layer = max(0, self.perception.backbone.panoptic_decoder.mask_transformer.num_layers - 1)
            perception["prior_evidence"] = self.conditioner(perception["queries"], logits, layer)
        prior = perception["prior_evidence"]
        residual = prior["shape_evidence"][0]
        if residual.shape != raw.shape:
            raise ValueError("Prior mask_feature_dim must match the actual PanSt3R mask head")
        perception["mask_embeddings"] = raw + prior["prior_gate"] * residual / math.sqrt(raw.shape[-1])
        return perception["mask_embeddings"]

    def refresh_queries(self, perception, query_delta):
        """Apply feedback through the checkpoint's actual query prediction heads.

        Uses the class embeddings captured during initial perception. Only the
        mask transformer must be resident on the query device, so inference may
        leave the frozen encoder and language encoder on CPU. Pixel features
        remain unchanged; high-resolution masks are decoded when requested.
        """
        head = self.perception.backbone.panoptic_decoder.mask_transformer
        queries = perception["queries"].to(device=head.query_feat.weight.device)
        if query_delta.ndim == 2:
            query_delta = query_delta.unsqueeze(0)
        if query_delta.shape != queries.shape:
            raise ValueError("Feedback must preserve shared B,Q,D query identity")
        queries = queries + query_delta.to(queries)
        normalized = head.decoder_norm(queries)
        language = head.lang_embed(normalized)
        language = language / (language.norm(dim=-1, keepdim=True) + 1e-7)
        embeddings = perception["class_embeddings"].to(language.device)
        logits = head.cls_logit_scale.exp() * language @ embeddings.T
        raw = head.mask_embed(normalized)[0]
        refreshed = {key: value for key, value in perception.items()
                     if key not in {"pred_masks", "aux_outputs", "prior_evidence"}}
        refreshed.update(queries=queries, pred_logits=logits,
                         raw_mask_embeddings=raw, mask_embeddings=raw)
        self.conditioned_mask_embeddings(refreshed)
        return refreshed

    def decode_masks(self, perception, *, size=None):
        """Reuse cached pixel features with current shared query embeddings."""
        embeddings = perception["mask_embeddings"]
        masks = []
        for index, features in enumerate(perception["mask_features"]):
            target = tuple(size) if size is not None else tuple(perception["view_shapes"][index])
            if size is not None:
                features = F.interpolate(features[None], target, mode="bilinear", align_corners=False)[0]
            logits = torch.einsum("qc,chw->qhw", embeddings.to(features), features)
            if logits.shape[-2:] != target:
                logits = F.interpolate(logits[None], target, mode="bilinear", align_corners=False)[0]
            if "feedback_mask_delta" in perception:
                delta = perception["feedback_mask_delta"][:, index].to(logits)
                logits = logits + F.interpolate(delta[None], target, mode="bilinear", align_corners=False)[0]
            masks.append(logits)
        return masks

    def configure_feedback(self, backend, *, rounds=3, size=64, perturbation_std=0.):
        """Enable online training feedback before constructing the optimizer."""
        from .training_feedback import TrainingFeedback
        device = next(self.parameters()).device
        self.feedback.to(device)
        self.feedback_refinement = TrainingFeedback(backend, rounds=rounds, size=size,
                                                    perturbation_std=perturbation_std)
        return self

    def perceive(self, views, classes, *, conditioner=None):
        output = self.perception.forward_scene(
            views, classes, query_conditioner=self.query_conditioner if conditioner is None else conditioner)
        self.conditioned_mask_embeddings(output)
        if self.conditioner is not None:
            output["pred_masks"] = self.decode_masks(output)
        return output

    def form_memberships(self, perception, views, state, *, pixels=None,
                         shape_evidence=None, ray_bundles=None, pixel_stride=1):
        cameras = [camera_from_view(view) for view in views]
        if pixels is None:
            pixels = [pixel_grid(c, stride=pixel_stride, device=state.means.device) for c in cameras]
        bundles = (ray_bundles if ray_bundles is not None else
                   [self.renderer.contributions(state, c, p) for c, p in zip(cameras, pixels)])
        maps = perception["mask_features"]
        sampled = [sample_image_features(f, p, c.width, c.height)
                   for f, p, c in zip(maps, pixels, cameras)]
        rays = concatenate_rays(bundles)
        ids, features, support = lift_features(rays, torch.cat(sampled), len(state.means))
        logits = self.membership(state, ids, features, support, perception["mask_embeddings"],
                                  shape_evidence=shape_evidence)
        prediction = MembershipPrediction(ids, logits, perception["pred_logits"],
                                           perception["queries"], support, features)
        return prediction, rays, pixels

    def refresh_memberships(self, perception, prediction, state, *, shape_evidence=None):
        """Reclassify the same lifted evidence after a shared query update."""
        if prediction.features is None:
            raise ValueError("Training query refresh requires the cached lifted feature field")
        logits = self.membership(state, prediction.gaussian_ids, prediction.features,
                                 prediction.support, perception["mask_embeddings"],
                                 shape_evidence=shape_evidence)
        return MembershipPrediction(prediction.gaussian_ids, logits, perception["pred_logits"],
                                     perception["queries"], prediction.support, prediction.features)

    def forward(self, views, classes, state=None, **kwargs):
        perception = self.perceive(views, classes)
        return self.refine_training(perception, views, state, **kwargs)

    def refine_training(self, perception, views, state=None, **kwargs):
        """Use an existing perception pass in fixed or native-geometry training."""
        result = dict(perception=perception)
        if state is not None:
            prediction, rays, pixels = self.form_memberships(perception, views, state, **kwargs)
            rendered = render_sparse_memberships(rays, prediction.gaussian_ids, prediction.probabilities)
            result.update(membership=prediction, rays=rays, pixels=pixels, rendered_memberships=rendered)
            if kwargs.get("shape_evidence") is not None:
                result["shape_evidence"] = kwargs["shape_evidence"]
        if self.training and self.feedback_refinement is not None:
            result = self.feedback_refinement(self, result, views, state)
        return result


def optimizer_groups(model, *, old_lr=1e-5, new_lr=1e-4, weight_decay=.05):
    """Reuse the pretrained decoder; train new conditioning/membership separately."""
    original, added = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (original if name.startswith("perception.") else added).append(parameter)
    return [dict(params=original, lr=old_lr, weight_decay=weight_decay),
            dict(params=added, lr=new_lr, weight_decay=weight_decay)]
