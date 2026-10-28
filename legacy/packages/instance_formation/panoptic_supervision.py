"""Full-vocabulary supervision through the patched, real PanSt3R criterion.

The project wrapper only packs variable-size views and explicit unknown masks.
Hungarian matching, class focal loss, mask BCE/Dice and point sampling remain
the upstream implementations, with the accompanying valid-pixel patch.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _label_image(value: Tensor, name: str) -> Tensor:
    value = torch.as_tensor(value)
    if value.ndim == 3 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != 2:
        raise ValueError(f"{name} must be H,W (or one-scene 1,H,W)")
    return value


def _mask_list(masks):
    if isinstance(masks, Tensor):
        if masks.ndim == 5 and masks.shape[0] == 1:
            return list(masks[0])
        if masks.ndim == 4:
            return list(masks)
        raise ValueError("pred_masks must be a view list, V,Q,H,W, or 1,V,Q,H,W")
    return list(masks)


def _pack_mask_views(masks, sizes, canvas, logits):
    """Keep auxiliary masks small; map each into the common normalized canvas.

    The original criterion samples predictions and GT at normalized points, so
    their spatial resolutions need not agree. No V,Q,H_image,W_image auxiliary
    tensor is materialized just to supervise a small decoder feature grid.
    """
    masks = _mask_list(masks)
    if len(masks) != len(sizes):
        raise ValueError("Auxiliary and final predictions must contain every view")
    if any(mask.ndim != 3 or mask.shape[0] != logits.shape[1] for mask in masks):
        raise ValueError("Every mask must preserve shared Q,H,W query order")
    masks = [mask.to(logits.device) for mask in masks]
    if len(set(sizes)) == 1 and len({tuple(mask.shape[-2:]) for mask in masks}) == 1:
        return torch.stack(masks)[None]
    height, width = canvas
    if all(tuple(mask.shape[-2:]) == size for mask, size in zip(masks, sizes)):
        return torch.stack([F.pad(mask, (0, width - w, 0, height - h))
                            for mask, (h, w) in zip(masks, sizes)])[None]
    out_h = max(mask.shape[-2] for mask in masks)
    out_w = max(mask.shape[-1] for mask in masks)
    yy, xx = torch.meshgrid(
        (torch.arange(out_h, device=logits.device, dtype=masks[0].dtype) + .5) / out_h,
        (torch.arange(out_w, device=logits.device, dtype=masks[0].dtype) + .5) / out_w,
        indexing='ij',
    )
    packed = []
    for mask, (h, w) in zip(masks, sizes):
        grid = torch.stack((2 * xx * width / w - 1, 2 * yy * height / h - 1), -1)[None]
        packed.append(F.grid_sample(mask[None], grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0])
    return torch.stack(packed)[None]


def pack_panoptic_supervision(predictions: Mapping, views: Sequence[Mapping], classes: Sequence[str]):
    """Pad views without treating padded/unlabelled pixels as background.

    Instance IDs must already be consistent across views. Class IDs index the
    supplied complete vocabulary; zero is a valid class, not a void marker.
    Instance ID zero follows PanSt3R's non-instance convention. Negative IDs
    and pixels outside ``pan_valid_mask`` / ``valid_mask`` are unknown.
    """
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("classes must be the complete, unique training vocabulary")
    logits = predictions["pred_logits"]
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("Supervise one scene at a time: pred_logits must be 1,Q,C")
    device = logits.device
    masks = _mask_list(predictions["pred_masks"])
    if len(masks) != len(views) or not views:
        raise ValueError("Predictions and annotations must contain the same ordered views")
    rows = []
    for view in views:
        instance = _label_image(view["pan_inst_id"], "pan_inst_id").to(device=device, dtype=torch.long)
        semantic = _label_image(view["pan_cls_id"], "pan_cls_id").to(device=device, dtype=torch.long)
        valid_value = view.get("pan_valid_mask", view.get("valid_mask"))
        if valid_value is None:
            raise ValueError("An explicit pan_valid_mask/valid_mask is required; missing labels are not background")
        valid = _label_image(valid_value, "valid_mask").to(device=device, dtype=torch.bool)
        if instance.shape != semantic.shape or valid.shape != instance.shape:
            raise ValueError("Instance, class and valid images must share a pixel domain")
        valid = valid & (instance >= 0) & (semantic >= 0)
        if valid.any() and int(semantic[valid].max()) >= len(classes):
            raise ValueError("A valid class ID lies outside the supplied vocabulary")
        rows.append((instance, semantic, valid))
    height = max(row[0].shape[0] for row in rows)
    width = max(row[0].shape[1] for row in rows)
    gt_views = []
    for instance, semantic, valid in rows:
        h, w = instance.shape
        padding = (0, width - w, 0, height - h)
        gt_views.append({
            "pan_inst_id": F.pad(instance, padding, value=-1)[None],
            "pan_cls_id": F.pad(semantic, padding, value=-1)[None],
            "valid_mask": F.pad(valid, padding, value=False)[None],
            "class_set": [";".join(classes)],
        })
    sizes = [tuple(row[0].shape) for row in rows]
    output = {"pred_logits": logits, "pred_masks": _pack_mask_views(masks, sizes, (height, width), logits)}
    if 'aux_outputs' in predictions:
        output['aux_outputs'] = [{
            'pred_logits': auxiliary['pred_logits'].to(device),
            'pred_masks': _pack_mask_views(auxiliary['pred_masks'], sizes, (height, width), logits),
        } for auxiliary in predictions['aux_outputs']]
    return output, gt_views


class PanopticSupervision(nn.Module):
    """Use PanopticLoss on all labelled instances and all supplied classes.

    Returns ``(total_loss, details)`` like upstream. A wholly unknown scene has
    zero classification and mask loss; a labelled empty scene still supervises
    non-object queries. No top-k objects or category whitelist is introduced.
    """

    def __init__(self, *, label_mode: str = "sigmoid", num_points: int = 2048,
                 dec_layers: int = 6, deep_supervision: bool = True,
                 class_weight: float = 1., mask_weight: float = 20.,
                 dice_weight: float = 1., no_obj_weight: float = .1,
                 oversample_ratio: float = 1., importance_sample_ratio: float = 1.):
        super().__init__()
        from panst3r.criterion import PanopticLoss
        from panst3r.criterion.matcher import sample_valid_point_coords  # verifies required patch
        if num_points <= 0 or label_mode not in ("sigmoid", "softmax"):
            raise ValueError("Positive sampling count and an upstream label mode are required")
        self.loss = PanopticLoss(
            dec_layers=dec_layers, deep_supervision=deep_supervision, label_mode=label_mode, num_points=num_points,
            class_weight=class_weight, mask_weight=mask_weight, dice_weight=dice_weight,
            no_obj_weight=no_obj_weight, oversample_ratio=oversample_ratio,
            importance_sample_ratio=importance_sample_ratio,
        )

    def forward(self, predictions: Mapping, views: Sequence[Mapping], classes: Sequence[str]):
        if predictions.get("label_mode", self.loss.label_mode) != self.loss.label_mode:
            raise ValueError("Criterion label mode must match the actual PanSt3R class head")
        expected_classes = len(classes) + int(self.loss.label_mode == "softmax")
        if predictions['pred_logits'].shape[-1] != expected_classes:
            raise ValueError("Class head and complete supervision vocabulary differ")
        packed, gts = pack_panoptic_supervision(predictions, views, classes)
        return self.loss.compute_loss(gts, packed, list(classes))
