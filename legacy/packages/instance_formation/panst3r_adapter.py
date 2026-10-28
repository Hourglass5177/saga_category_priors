"""Shared, differentiable scene queries around the real PanSt3R checkpoint.

One scene is a sequence of upstream-preprocessed ``img[1,3,H,W]`` views.
All views enter the low-resolution MUSt3R memory and panoptic query update;
the same final queries then decode each high-resolution view in input order.
No pretrained network is replaced by a project-side approximation.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import inspect
import sys
from typing import Callable, Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


PANST3R_REVISION = "0253909812ce570d35f2325a20a591e4785f7d7d"
MUST3R_REVISION = "efc5b08fbbaba814706880932ba2497472096925"
DUST3R_REVISION = "bb9f9f54826b4077ed9fd075308eb2fe2d4666f9"
CROCO_REVISION = "d7de0705845239092414480bd829228723bf20de"


def add_upstream_paths(panst3r_root: str | Path, must3r_root: str | Path) -> None:
    """Expose actual checkouts; MUSt3R resolves its pinned submodules itself."""
    paths = [Path(panst3r_root).resolve() / "src", Path(must3r_root).resolve()]
    for path, required in zip(paths, ("panst3r/panst3r.py", "must3r/model/__init__.py")):
        if not (path / required).is_file():
            raise FileNotFoundError(f"Missing upstream source: {path / required}")
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def load_panst3r_checkpoint(
    checkpoint_path: str | Path, *, panst3r_root: str | Path | None = None,
    must3r_root: str | Path | None = None, device: str | torch.device = "cpu",
) -> nn.Module:
    """Call the original ``PanSt3R.from_checkpoint`` without replacing backbones.

    DINO/SigLIP caches must be available wherever the checkpoint constructor
    requests them. This function neither downloads substitute weights nor
    supplies a random fallback. Call the returned model's ``set_vocab`` when
    the checkpoint does not already contain the requested fixed vocabulary.
    """
    if (panst3r_root is None) != (must3r_root is None):
        raise ValueError("Provide both upstream checkout roots or neither")
    if panst3r_root is not None:
        add_upstream_paths(panst3r_root, must3r_root)
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    from panst3r import PanSt3R
    return PanSt3R.from_checkpoint(str(path)).to(device)


class SharedQueryPanSt3R(nn.Module):
    """Two-resolution execution of an already loaded PanSt3R model.

    Output shapes (one scene, no artificial batch/view reshuffling):
      * ``pred_masks``: list of V tensors ``[Q,H_v,W_v]``, mask logits.
      * ``pred_logits``: ``[1,Q,C]`` for the official sigmoid head;
        ``[1,Q,C+1]`` only when the supplied head uses softmax.
      * ``queries``: ``[1,Q,D]``, connected to decoder/conditioner gradients.
      * ``mask_features``: list of V ``[D_mask,Hf_v,Wf_v]`` tensors at the
        checkpoint upscaler's native output stride, in network-image space.
      * ``mask_embeddings``: ``[Q,D_mask]`` from the original query mask head.

    ``query_conditioner(q, class_logits, layer_index)`` returns a B,Q,D
    increment (or a dict with ``query_delta``). Its class input is logits,
    not an invented no-object softmax. Optional output-device transfers keep
    autograd connections and permit CPU storage of large per-view outputs.
    """

    def __init__(
        self, model: nn.Module, *, low_resolution: int = 256,
        coarse_mask_resolution: int = 32, checkpoint_features: bool = True,
        output_device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if low_resolution < 16 or coarse_mask_resolution < 1:
            raise ValueError("Positive low-resolution and coarse mask sizes are required")
        head = model.panoptic_decoder
        if not hasattr(head, "extract_features") or "detach_queries" not in inspect.signature(head.mask_transformer.forward).parameters:
            raise RuntimeError("Apply experiments/instance_formation/patches/panst3r.patch to the pinned PanSt3R checkout")
        self.backbone = model
        self.low_resolution = low_resolution
        self.coarse_mask_resolution = coarse_mask_resolution
        self.checkpoint_features = checkpoint_features
        self.output_device = output_device

    @property
    def query_dim(self) -> int:
        return self.backbone.panoptic_decoder.mask_transformer.lang_embed.in_features

    def _view(self, value: Mapping[str, Tensor] | Tensor) -> tuple[Tensor, Tensor]:
        image = value["img"] if isinstance(value, Mapping) else value
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4 or image.shape[:2] != (1, 3) or not image.is_floating_point():
            raise ValueError("Each scene view must have floating img[1,3,H,W], normalized as upstream to [-1,1]")
        patch = self.backbone.must3r_encoder.patch_size
        if isinstance(patch, (tuple, list)):
            patch = patch[0]
        if any(size % patch for size in image.shape[-2:]):
            raise ValueError(f"Preprocess view dimensions to multiples of the backbone patch size {patch}")
        shape = value.get("true_shape") if isinstance(value, Mapping) else None
        if shape is None:
            shape = torch.tensor(image.shape[-2:], device=image.device).view(1, 2)
        else:
            shape = torch.as_tensor(shape, device=image.device).reshape(1, 2).long()
        if sorted(shape[0].tolist()) != sorted(image.shape[-2:]):
            raise ValueError("true_shape must match image size (portrait transpose is supported)")
        # ManyAR_PatchEmbed requires a landscape storage layout. Keep the
        # native true_shape, and restore the caller's pixel layout on output.
        if image.shape[-2] > image.shape[-1]:
            image = image.transpose(-1, -2)
        return image, shape

    def _low_view(self, image: Tensor, shape: Tensor) -> tuple[Tensor, Tensor]:
        patch = self.backbone.must3r_encoder.patch_size
        patch = patch[0] if isinstance(patch, (tuple, list)) else patch
        factor = min(1.0, self.low_resolution / max(image.shape[-2:]))
        size = tuple(max(patch, round(s * factor / patch) * patch) for s in image.shape[-2:])
        if size == image.shape[-2:]:
            return image, shape
        low = F.interpolate(image, size=size, mode="bilinear", align_corners=False, antialias=True)
        # Upstream may store a portrait view in a landscape tensor.
        native = size if bool(shape[0, 0] <= shape[0, 1]) == (size[0] <= size[1]) else size[::-1]
        return low, shape.new_tensor(native).view(1, 2)

    def _encode(self, image: Tensor, shape: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        images, shapes = image[:, None], shape[:, None]
        encoded, pos = self.backbone.forward_must3r_encoder(images, shapes, max_bs=1)
        dino = self.backbone.forward_dino(images, shapes, max_bs=1, verbose=False)
        return encoded, pos, dino

    def _memory(self, low_views, encodings):
        """Use the real MUSt3R memory update, including every view exactly once."""
        model = self.backbone
        context = nullcontext if model.must3r_decoder_requires_grad else torch.no_grad
        memory, start = None, 0
        with context():
            while start < len(encodings):
                count = model.must3r_params['init_num_views' if start == 0 else 'batch_num_views']
                stop = min(start + max(1, count), len(encodings))
                xs = [encodings[i][0] for i in range(start, stop)]
                positions = [encodings[i][1] for i in range(start, stop)]
                shapes = [low_views[i][1][:, None] for i in range(start, stop)]
                if len({tuple(x.shape[2:]) for x in xs}) == 1:
                    x, pos, shape = torch.cat(xs, 1), torch.cat(positions, 1), torch.cat(shapes, 1)
                    memory = model.must3r_decoder(x, pos, shape, memory, render=False, return_feats=False)[0]
                else:
                    memory = model.must3r_decoder.forward_list(xs, positions, shapes, memory, render=False, return_feats=False)[0]
                start = stop
        return memory

    def _features(self, image, shape, encoded, pos, dino, memory):
        from panst3r.engine.must3r import inference_decoder_render
        _, decoded = inference_decoder_render(
            self.backbone.must3r_decoder, encoded, pos, shape[:, None], memory,
            requires_grad=self.backbone.must3r_decoder_requires_grad,
        )
        head = self.backbone.panoptic_decoder

        def extract(x, y, d, im, p, sh):
            fpn, mask = head.extract_features((x, y, d), im[:, None], p, sh[:, None], max_bs=1)
            return (*fpn, mask)

        args = (encoded, decoded, dino, image, pos, shape)
        if self.checkpoint_features and torch.is_grad_enabled():
            values = checkpoint(extract, *args, use_reentrant=False)
        else:
            values = extract(*args)
        return list(values[:-1]), values[-1]

    def _class_embeddings(self, classes: Sequence[str] | Tensor) -> Tensor:
        head = self.backbone.panoptic_decoder
        if not isinstance(classes, Tensor):
            if not classes or len(set(classes)) != len(classes):
                raise ValueError("Provide the complete, unique class vocabulary")
            return head.class_embeddings(list(classes))
        if classes.ndim != 2 or classes.shape[1] != head.mask_transformer.lang_embed.out_features:
            raise ValueError("Class embeddings must be C,language_dim from the actual text encoder")
        embeddings = F.normalize(classes, dim=-1)
        if head.label_mode == "softmax":
            embeddings = torch.cat((embeddings, head.nocls_token[None]), 0)
        return embeddings

    def forward_scene(
        self, views, classes, query_conditioner: Callable | None = None, *,
        view_callback: Callable | None = None, retain_view_outputs: bool = True,
    ) -> dict:
        """Decode one scene, optionally consuming each high-resolution view.

        ``view_callback(index, mask_features, mask_logits, final_info)`` runs
        synchronously in input order. The feature and logit tensors use the
        caller's image orientation and ``output_device``. ``final_info`` holds
        the final shared queries, class logits and original mask embeddings.
        With ``retain_view_outputs=False``, high-resolution tensors are owned
        only by the current iteration and the callback. Inference callers
        should use ``eval()`` and ``torch.inference_mode()`` and retain only
        the callback's reduced statistics to bound GPU memory across views.
        """
        if view_callback is not None and not callable(view_callback):
            raise TypeError("view_callback must be callable")
        if not retain_view_outputs and view_callback is None:
            raise ValueError("A callback is required when view outputs are not retained")
        if isinstance(views, Tensor):
            if views.ndim != 4:
                raise ValueError("A scene tensor must be V,3,H,W")
            views = list(views)
        if not views:
            raise ValueError("A scene needs at least one view")
        input_shapes = [tuple((view['img'] if isinstance(view, Mapping) else view).shape[-2:]) for view in views]
        prepared = [self._view(view) for view in views]
        device = prepared[0][0].device
        if any(image.device != device for image, _ in prepared):
            raise ValueError("All input views must use one device")
        low_views = [self._low_view(*view) for view in prepared]
        encodings = [self._encode(*view) for view in low_views]
        memory = self._memory(low_views, encodings)
        fpn_by_view, masks_by_view = [], []
        for (image, shape), (encoded, pos, dino) in zip(low_views, encodings):
            fpn, mask = self._features(image, shape, encoded, pos, dino, memory)
            h, w = mask.shape[-2:]
            scale = min(1.0, self.coarse_mask_resolution / max(h, w))
            size = (max(1, round(h * scale)), max(1, round(w * scale)))
            mask = F.interpolate(mask.flatten(0, 1), size=size, mode="bilinear", align_corners=False).unflatten(0, (1, 1))
            fpn_by_view.append(fpn)
            masks_by_view.append(mask)
        head = self.backbone.panoptic_decoder
        embeddings = self._class_embeddings(classes).to(device)
        retain_auxiliary = self.training and torch.is_grad_enabled()
        shared = head.mask_transformer(
            [list(level) for level in zip(*fpn_by_view)], masks_by_view,
            [shape[:, None] for _, shape in low_views], embeddings,
            max_bs=1, deep_supervision=retain_auxiliary, multi_ar=True,
            query_conditioner=query_conditioner, detach_queries=False,
        )
        queries = shared["out_queries"]
        output_device = self.output_device or device
        final_info = {
            "pred_logits": shared["pred_logits"].to(output_device),
            "queries": queries.transpose(0, 1).to(output_device),
            "class_embeddings": embeddings.to(output_device),
            "mask_embeddings": head.mask_transformer.mask_embed(head.mask_transformer.decoder_norm(queries).transpose(0, 1))[0].to(output_device),
            "label_mode": head.label_mode,
            "view_shapes": input_shapes,
            "all_view_count": len(prepared),
        }
        if retain_auxiliary:
            final_info["aux_outputs"] = [{
                "pred_logits": auxiliary['pred_logits'].to(output_device),
                "pred_masks": [
                    (mask[0, 0].transpose(-1, -2) if input_shapes[index][0] > input_shapes[index][1] else mask[0, 0]).to(output_device)
                    for index, mask in enumerate(auxiliary['pred_masks'])
                ],
            } for auxiliary in shared['aux_outputs']]
        # Query autograd retains what training needs. Inference can release the
        # coarse decoder outputs before allocating any high-resolution features.
        del shared, fpn_by_view, masks_by_view
        masks, features = [], []
        for index, (image, shape) in enumerate(prepared):
            encoding = encodings[index] if image.shape == low_views[index][0].shape else self._encode(image, shape)
            high_fpn, mask_features = self._features(image, shape, *encoding, memory)
            del high_fpn
            _, mask, _ = head.mask_transformer.forward_prediction_heads(queries, mask_features, embeddings, max_bs=1)
            mask = F.interpolate(mask[:, 0], size=image.shape[-2:], mode="bilinear", align_corners=False)[0]
            mask_feature = mask_features[0, 0]
            if input_shapes[index][0] > input_shapes[index][1]:
                mask, mask_feature = mask.transpose(-1, -2), mask_feature.transpose(-1, -2)
            mask, mask_feature = mask.to(output_device), mask_feature.to(output_device)
            if retain_view_outputs:
                masks.append(mask)
                features.append(mask_feature)
            if view_callback is not None:
                view_callback(index, mask_feature, mask, final_info)
            del encoding, mask_features, mask_feature, mask
        if retain_view_outputs:
            final_info.update(pred_masks=masks, mask_features=features)
        return final_info

    def stream_scene(
        self, views, classes, query_conditioner: Callable | None = None, *,
        view_callback: Callable,
    ) -> dict:
        """Consume each high-resolution view and return only shared scene data.

        Callback signature and inference memory requirements match
        :meth:`forward_scene`. Callback exceptions propagate to the caller.
        """
        return self.forward_scene(
            views, classes, query_conditioner=query_conditioner,
            view_callback=view_callback, retain_view_outputs=False,
        )

    def forward(self, views, classes, query_conditioner=None):
        return self.forward_scene(views, classes, query_conditioner=query_conditioner)
