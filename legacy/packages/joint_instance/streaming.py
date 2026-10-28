"""Bounded-device execution of the existing four-role joint instance model.

Every original Gaussian competes for every object/region. Only point features
reside on the CPU; differentiable reductions replace dense N*K*R outputs.
This is an execution path, not subsampling, voxel membership or a slot cap.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import JointInstanceModel
from .observations import _DetachedParentRegions
from .structure import gaussian_visibility, geometry_from_moments
from .types import InstanceState, SceneInput


def _recompute(function, *args):
    return checkpoint(function, *args, use_reentrant=False) if torch.is_grad_enabled() else function(*args)


@dataclass
class StreamedResult:
    ray_mass: Tensor
    region_mass: Tensor
    class_logits: Tensor
    existence_logits: Tensor
    object_features: Tensor
    region_features: Tensor
    object_centers: Tensor
    region_centers: Tensor
    point_chunks: tuple[Tensor, ...]
    diagnostics: dict


class StreamedScene:
    """Reusable label-free spatial and contribution indices; full features stay on CPU."""

    @torch.no_grad()
    def __init__(self, model: JointInstanceModel, source: SceneInput):
        if model.config.repair_backbone:
            raise ValueError('The five-role point-feedback branch needs its own streamed reduction')
        if source.features.device.type != 'cpu':
            raise ValueError('Keep complete input features on CPU')
        self.model = model
        self.device = next(model.parameters()).device
        self.chunk = model.config.point_chunk_size
        self.source = source
        self.scene = replace(source, xyz=source.xyz.to(self.device),
            rays=source.rays.to(self.device), observations=[x.to(self.device) for x in source.observations],
            ray_features=None if source.ray_features is None else source.ray_features.to(self.device))
        xyz = self.scene.xyz
        self.normalized, self.origin, self.scale = model._scene_coordinates(xyz)
        cells = torch.floor(xyz/model.config.voxel_size).long()
        unique, self.inverse = torch.unique(cells, dim=0, sorted=True, return_inverse=True)
        self.count = torch.bincount(self.inverse, minlength=len(unique)).to(xyz)
        centers = xyz.new_zeros(len(unique), 3).index_add_(0, self.inverse, xyz)
        self.centers = centers/self.count[:, None]
        lower = unique.amin(0)-1
        extent = unique.amax(0)-lower+2
        strides = torch.stack((extent[1]*extent[2], extent[2], extent.new_tensor(1)))
        keys = ((unique-lower)*strides).sum(-1)
        sorted_keys, order = keys.sort()
        self.neighbours = []
        self.neighbour_count = self.count.new_ones(len(unique))
        for offset in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
            query_keys = ((unique+unique.new_tensor(offset)-lower)*strides).sum(-1)
            pos = torch.searchsorted(sorted_keys, query_keys)
            bounded = pos.clamp_max(len(sorted_keys)-1)
            valid = (pos < len(sorted_keys)) & (sorted_keys[bounded] == query_keys)
            target = torch.where(valid)[0]
            self.neighbours.append((target, order[bounded[valid]]))
            self.neighbour_count.index_add_(0, target, torch.ones_like(target, dtype=xyz.dtype))
        minimum = xyz.new_full((len(xyz),), float('inf'))
        next_index = self.normalized.square().sum(-1).argmax()
        anchors = []
        for _ in range(model.config.num_objects):
            anchors.append(next_index)
            distance = (self.normalized-self.normalized[next_index]).square().sum(-1)
            minimum = torch.minimum(minimum, distance)
            next_index = minimum.argmax()
        self.anchor_indices = torch.stack(anchors)
        self.visibility = gaussian_visibility(self.scene)
        # Partition edges by point block, retaining their complete physical mass.
        rays = self.scene.rays
        block_ids = torch.div(rays.gaussian_index, self.chunk, rounding_mode='floor')
        order = torch.argsort(block_ids, stable=True)
        counts = torch.bincount(block_ids, minlength=(len(xyz)+self.chunk-1)//self.chunk).cpu().tolist()
        self.edges = []
        offset = 0
        for block, count in enumerate(counts):
            selected = order[offset:offset+count]
            ray_ids, inverse_ray = torch.unique(rays.ray_index[selected], sorted=True, return_inverse=True)
            self.edges.append((ray_ids, inverse_ray,
                rays.gaussian_index[selected]-block*self.chunk, rays.weight[selected]))
            offset += count

    def _point_block(self, index, features):
        start, stop = index*self.chunk, (index+1)*self.chunk
        inverse = self.inverse[start:stop]
        local = (self.scene.xyz[start:stop]-self.centers[inverse])/self.model.config.voxel_size
        return self.model._encode_point_chunk(features.to(self.device), self.normalized[start:stop], local).cpu()

    def _pool_point_block(self, point, inverse):
        point = point.to(self.device)
        return point.new_zeros(len(self.count), point.shape[-1]).index_add(0, inverse, point)

    def _local_block(self, point, pooled, neighbours, inverse):
        return self.model._encode_local_chunk(point.to(self.device), pooled, neighbours, inverse).cpu()

    def encode_points(self):
        points, pooled = [], None
        for i, start in enumerate(range(0, len(self.scene.xyz), self.chunk)):
            point = _recompute(partial(self._point_block, i), self.source.features[start:start+self.chunk])
            points.append(point)
            value = _recompute(self._pool_point_block, point, self.inverse[start:start+self.chunk])
            pooled = value if pooled is None else pooled+value
        pooled = pooled/self.count[:, None]
        neighbours = pooled.clone()
        for target, source in self.neighbours:
            neighbours = neighbours.index_add(0, target, pooled[source])
        neighbours = neighbours/self.neighbour_count[:, None]
        return tuple(_recompute(self._local_block, point, pooled, neighbours,
            self.inverse[i*self.chunk:(i+1)*self.chunk]) for i, point in enumerate(points))

    def _initial_slots(self, points):
        anchors = self.normalized[self.anchor_indices]
        selected = anchors.new_zeros(len(anchors), self.model.config.hidden_dim)
        for i, point in enumerate(points):
            where = torch.where(torch.div(self.anchor_indices, self.chunk, rounding_mode='floor') == i)[0]
            if len(where):
                local = (self.anchor_indices[where]-i*self.chunk).cpu()
                selected = selected.index_copy(0, where, point[local].to(self.device))
        objects = self.model.object_queries+selected+self.model.position_encoder(anchors)
        regions = objects[:, None]+self.model.region_queries[None]
        return objects, regions, anchors, anchors[:, None]+self.model.region_offsets[None]

    def _keys(self, objects, regions):
        m = self.model
        return (F.normalize(m.object_key(objects), dim=-1), F.normalize(m.region_key(regions), dim=-1),
            m.existence_head(objects).squeeze(-1), F.softplus(m.object_bandwidth(objects).squeeze(-1))+.1,
            F.softplus(m.region_bandwidth(regions).squeeze(-1))+.05)

    def _decode_block(self, index, points, object_centers, region_centers, *keys):
        return self.model._decode_chunk(points.to(self.device),
            self.normalized[index*self.chunk:(index+1)*self.chunk], *keys,
            object_centers, region_centers)

    def _statistics_block(self, index, points, object_centers, region_centers, *keys):
        assignment, regions = self._decode_block(index, points, object_centers, region_centers, *keys)
        start, stop = index*self.chunk, (index+1)*self.chunk
        x = self.scene.xyz[start:stop]-self.origin
        point = points.to(self.device)
        mass = regions.sum(0)
        features = torch.einsum('nkr,nd->krd', regions, point)
        # Pool centers in the same normalized domain as the original implementation.
        positions = torch.einsum('nkr,nd->krd', regions, self.normalized[start:stop])
        first = torch.einsum('nkr,nd->krd', regions, x)
        second = torch.einsum('nkr,nd,ne->krde', regions, x, x)
        visible = torch.einsum('nkr,n->kr', regions, self.visibility[start:stop])
        object_features = regions.sum(-1).T @ point
        ray_ids, ray_index, gaussian_index, weight = self.edges[index]
        k, r = regions.shape[1:]
        # Bound edge gathering too: a dense image can have many contributors per point block.
        projected = assignment.new_zeros(len(ray_ids), 1+k+2*k*r)
        negative = _DetachedParentRegions.apply(regions, assignment[:, 1:, None].detach())
        memberships = torch.cat((assignment, regions.flatten(1), negative.flatten(1)), -1)
        for start_edge in range(0, len(weight), 8192):
            sl = slice(start_edge, start_edge+8192)
            projected = projected.index_add(0, ray_index[sl], memberships[gaussian_index[sl]]*weight[sl, None])
        return mass, features, positions, first, second, visible, object_features, projected

    def aggregate(self, points, objects, regions, object_centers, region_centers):
        keys = self._keys(objects, regions)
        totals = None
        k, r = self.model.config.num_objects, self.model.config.num_regions
        projected = objects.new_zeros(self.scene.rays.num_rays, 1+k+2*k*r)
        for i, point in enumerate(points):
            values = _recompute(partial(self._statistics_block, i), point, object_centers, region_centers, *keys)
            totals = list(values[:-1]) if totals is None else [a+b for a,b in zip(totals, values[:-1])]
            projected = projected.index_add(0, self.edges[i][0], values[-1])
        mass, features, positions, first, second, visible, object_features = totals
        geometry = geometry_from_moments(self.origin, mass, first, second, visible,
            destroy_scale=self.model.config.destroy_scale, destroy_relations=self.model.config.destroy_relations)
        state = InstanceState(objects.new_empty(0, k+1), objects.new_empty(0, k, r),
            self.model.class_head(objects), keys[2], object_features/mass.sum(-1).clamp_min(1e-8)[:, None], regions)
        structure = self.model.structure(geometry, state, mode=self.model.config.structure_mode,
                                         class_prior=self.model.class_prior)
        ray_mass = projected[:, :k+1]
        region_mass = projected[:, k+1:k+1+k*r].reshape(-1,k,r)
        negative_mass = projected[:, k+1+k*r:].reshape(-1,k,r)
        if self.model.observation_model is None:
            from .types import ObservationResult
            observation = ObservationResult(ray_mass.sum()*0, objects.new_zeros(k,2),
                objects.new_zeros(k,r,2), {}, {})
        else:
            observation = self.model.observation_model.evaluate_projected(self.scene, ray_mass, region_mass, negative_mass)
        return mass, features, positions, structure, observation, state, ray_mass, region_mass

    def _update(self, objects, regions, object_centers, region_centers, *points):
        mass, features, positions, structure, observation, state, _, _ = self.aggregate(
            points, objects, regions, object_centers, region_centers)
        part_features = features/mass.clamp_min(1e-8)[..., None]
        part_centers = positions/mass.clamp_min(1e-8)[..., None]
        object_mass = mass.sum(-1).clamp_min(1e-8)
        object_features = features.sum(1)/object_mass[:, None]
        object_centers = positions.sum(1)/object_mass[:, None]
        m = self.model
        object_input = (object_features+m.object_observation(observation.object_messages)
            +structure['object_messages']+m.class_message(state.class_logits.softmax(-1))+part_features.mean(1))
        objects = m.object_norm(m.object_update(object_input, objects))
        region_input = part_features+m.region_observation(observation.region_messages)+structure['region_messages']+objects[:,None]
        shape = regions.shape
        regions = m.region_norm(m.region_update(region_input.reshape(-1, shape[-1]),
            regions.reshape(-1, shape[-1])).reshape(shape))
        return objects, regions, object_centers, part_centers, observation.loss

    def forward(self):
        points = self.encode_points()
        objects, regions, object_centers, region_centers = self._initial_slots(points)
        losses = []
        for _ in range(self.model.config.iterations):
            update = _recompute(self._update, objects, regions, object_centers, region_centers, *points)
            objects, regions, object_centers, region_centers = update[:4]
            losses.append(update[4])
        _, _, _, structure, observation, state, ray_mass, region_mass = self.aggregate(
            points, objects, regions, object_centers, region_centers)
        return StreamedResult(ray_mass, region_mass, state.class_logits, state.existence_logits,
            objects, regions, object_centers, region_centers, points,
            dict(observation_loss=observation.loss, role_posteriors=observation.role_posteriors,
                 structure_scores=structure['scores'], category_confidence=structure['category_confidence'],
                 observation_iteration_losses=losses))

    def assignment_chunks(self, result):
        """Full, original-order memberships; caller decides how to reduce/save them."""
        keys = self._keys(result.object_features, result.region_features)
        for i, points in enumerate(result.point_chunks):
            yield self._decode_block(i, points, result.object_centers, result.region_centers, *keys)

    def project(self, result, rays):
        """Project additional loss/diagnostic rays without feeding them into inference."""
        rays = rays.to(self.device)
        block_ids = torch.div(rays.gaussian_index, self.chunk, rounding_mode='floor')
        order = torch.argsort(block_ids, stable=True)
        counts = torch.bincount(block_ids, minlength=len(result.point_chunks)).cpu().tolist()
        keys = self._keys(result.object_features, result.region_features)
        output = result.ray_mass.new_zeros(rays.num_rays, self.model.config.num_objects+1)
        offset = 0
        for i, (point, count) in enumerate(zip(result.point_chunks, counts)):
            if not count:
                continue
            selected = order[offset:offset+count]
            ray_ids, inverse = torch.unique(rays.ray_index[selected], sorted=True, return_inverse=True)
            gi = rays.gaussian_index[selected]-i*self.chunk
            weight = rays.weight[selected]
            offset += count
            def compute(point, object_centers, region_centers, *keys,
                        i=i, gi=gi, weight=weight, inverse=inverse, count=len(ray_ids)):
                assignment, _ = self._decode_block(i, point, object_centers, region_centers, *keys)
                mass = assignment.new_zeros(count, assignment.shape[1])
                for start in range(0, len(weight), 8192):
                    sl = slice(start, start+8192)
                    mass = mass.index_add(0, inverse[sl], assignment[gi[sl]]*weight[sl,None])
                return mass
            values = _recompute(compute, point, result.object_centers, result.region_centers, *keys)
            output = output.index_add(0, ray_ids, values)
        return output
