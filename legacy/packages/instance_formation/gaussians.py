"""Native 3DGS parameters, retaining the PLY layout used by scene/GaussianModel.

The small CPU-capable loader follows ``scene/gaussian_model.py::load_ply``.
SH coefficients, log scales and opacity logits are preserved without converting
the scene into an XYZ/RGB surrogate. Rendering uses activated parameters only.
"""
from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class GaussianState(nn.Module):
    def __init__(self, means: Tensor, log_scales: Tensor, rotations: Tensor,
                 opacity_logits: Tensor, sh: Tensor, original_ids: Tensor | None = None):
        super().__init__()
        self.means = nn.Parameter(means)
        self.log_scales = nn.Parameter(log_scales)
        self.rotations = nn.Parameter(rotations)
        self.opacity_logits = nn.Parameter(opacity_logits.reshape(-1))
        self.sh = nn.Parameter(sh)
        self.register_buffer("original_ids", torch.arange(len(means), device=means.device)
                             if original_ids is None else original_ids)

    @classmethod
    def from_ply(cls, path: str | Path, *, device="cpu", trainable=False):
        from plyfile import PlyData

        vertex = PlyData.read(str(path))["vertex"]
        names = vertex.data.dtype.names
        columns = lambda keys: np.column_stack([vertex[k] for k in keys]).astype(np.float32)
        ordered = lambda prefix: sorted((k for k in names if k.startswith(prefix)),
                                       key=lambda k: int(k.rsplit("_", 1)[1]))
        xyz = columns(("x", "y", "z"))
        scales = columns(ordered("scale_"))
        if scales.shape[1] == 1:  # Teacher SAGA stores isotropic scales in some exports.
            scales = np.repeat(scales, 3, axis=1)
        dc = columns(ordered("f_dc_"))[:, None, :]
        rest_names = ordered("f_rest_")
        rest = (columns(rest_names).reshape(len(xyz), 3, -1).transpose(0, 2, 1)
                if rest_names else np.empty((len(xyz), 0, 3), np.float32))
        arrays = (xyz, scales, columns(ordered("rot_")),
                  np.asarray(vertex["opacity"]).astype(np.float32),
                  np.concatenate((dc, rest), axis=1))
        state = cls(*(torch.as_tensor(np.ascontiguousarray(a), device=device) for a in arrays))
        return state.requires_grad_(trainable)

    @property
    def scales(self):
        return self.log_scales.exp()

    @property
    def quats(self):
        return F.normalize(self.rotations, dim=-1)

    @property
    def opacities(self):
        return self.opacity_logits.sigmoid()

    @property
    def sh_degree(self):
        return math.isqrt(self.sh.shape[1]) - 1

    def render_parameters(self):
        return dict(means=self.means, quats=self.quats, scales=self.scales,
                    opacities=self.opacities)

    def optimizer_groups(self, spatial_lr_scale=1.):
        # Native 3DGS defaults, independently selectable for matched ablations.
        return [dict(params=[getattr(self, key)], name=key, lr=lr)
                for key, lr in (("means", 1.6e-4 * spatial_lr_scale),
                                ("log_scales", .005), ("rotations", .001),
                                ("opacity_logits", .05), ("sh", .0025))]

    @torch.no_grad()
    def reindex(self, keep: Tensor, children: Tensor | None = None, *,
                optimizer: torch.optim.Optimizer | None = None,
                child_means: Tensor | None = None) -> Tensor:
        """Apply upstream prune/clone/split ancestry to all native parameters.

        The returned parent row indices also reindex lifted features/members.
        New children start with fresh optimizer moments; retained points keep
        their moments. Geometry splitting itself remains the upstream strategy.
        """
        keep = torch.where(keep)[0] if keep.dtype == torch.bool else keep
        children = keep.new_empty(0) if children is None else children
        parents = torch.cat((keep, children))
        for name, old in list(self.named_parameters(recurse=False)):
            values = old[parents].clone()
            if name == "means" and child_means is not None:
                values[len(keep):] = child_means
            new = nn.Parameter(values, requires_grad=old.requires_grad)
            setattr(self, name, new)
            if optimizer is not None:
                state = optimizer.state.pop(old, {})
                for key, value in list(state.items()):
                    if isinstance(value, Tensor) and value.shape == old.shape:
                        state[key] = torch.cat((value[keep], torch.zeros_like(value[children])))
                optimizer.state[new] = state
                for group in optimizer.param_groups:
                    group["params"] = [new if p is old else p for p in group["params"]]
        self.original_ids = self.original_ids[parents]
        return parents

    @torch.no_grad()
    def save_ply(self, path: str | Path):
        from plyfile import PlyData, PlyElement

        cpu = lambda t: t.detach().cpu().numpy().astype(np.float32)
        dc, rest = cpu(self.sh[:, 0]), cpu(self.sh[:, 1:].transpose(1, 2)).reshape(len(self.means), -1)
        arrays = [cpu(self.means), np.zeros((len(self.means), 3), np.float32), dc, rest,
                  cpu(self.opacity_logits)[:, None], cpu(self.log_scales), cpu(self.rotations)]
        names = ["x", "y", "z", "nx", "ny", "nz"]
        names += [f"f_dc_{i}" for i in range(3)]
        names += [f"f_rest_{i}" for i in range(rest.shape[1])]
        names += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
        records = np.empty(len(self.means), dtype=[(n, "f4") for n in names])
        values = np.concatenate(arrays, axis=1)
        for i, name in enumerate(names):
            records[name] = values[:, i]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(records, "vertex")]).write(str(path))
