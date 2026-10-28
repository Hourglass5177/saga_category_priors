"""Training-only CPU diagnosis: frozen splat centers/extents versus mesh hits.

No target or model is changed. Mesh hits and instance IDs are diagnostic GT,
never automatic image observations. Fixed spatial sampling is independent of GT.
Plan/compare use the project CPU runtime; raycast uses an existing Open3D CPU
environment because the project runtime does not contain Open3D.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')
OUT = ROOT / 'alignment-review/surface-diagnosis'
SCENES = ('00777c41d4', '00a231a370')


def ellipsoid_ray_geometry(offset, direction, rotation, scales, depth):
    """Closest ellipsoid point on the camera ray and mesh-hit Mahalanobis norm."""
    import torch
    local_offset = torch.bmm(offset[:, None], rotation)[:, 0]/scales
    local_direction = torch.bmm(direction[:, None], rotation)[:, 0]/scales
    denominator = local_direction.square().sum(-1)
    peak_z = (local_offset*local_direction).sum(-1)/denominator
    surface_mahal_sq = (local_offset-depth[:, None]*local_direction).square().sum(-1)
    return peak_z, surface_mahal_sq


def plan():
    import torch
    from category_priors.joint_instance.data import read_cameras
    from category_priors.joint_instance.native_rendering import (
        read_reconstruction_camera_settings, camera_at_reconstruction_resolution,
        native_camera_matrices)
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    for sid in SCENES:
        destination = OUT / sid
        destination.mkdir(exist_ok=True)
        if (destination/'plan.json').exists():
            raise FileExistsError(destination/'plan.json')
        root = ROOT/'scenes'/sid
        prep = json.loads((root/'scene_preparation_manifest.json').read_text())
        selected = json.loads((ROOT/'evidence'/sid/'selected-views.json').read_text())['views']
        settings = read_reconstruction_camera_settings(root/'output_models')
        cameras = dict(read_cameras(root/'fastRecon/dense/sparse/0'))
        rows = []
        for i, name in enumerate(selected):
            camera = camera_at_reconstruction_resolution(cameras[name], settings)
            view, projection, _, _ = native_camera_matrices(camera,
                principal_point_shift=settings['allow_principle_point_shift'])
            c2w = torch.linalg.inv(view)
            p_camera = projection @ c2w
            yy, xx = np.meshgrid(np.arange(4, camera.height, 8), np.arange(4, camera.width, 8), indexing='ij')
            pixels = np.column_stack([xx.ravel(), yy.ravel()])
            ndc = (pixels*2+1)/[camera.width, camera.height]-1
            direction_camera = np.column_stack([(ndc[:, 0]-float(p_camera[0, 2]))/float(p_camera[0, 0]),
                (ndc[:, 1]-float(p_camera[1, 2]))/float(p_camera[1, 1]), np.ones(len(pixels))])
            directions = (direction_camera @ c2w[:3, :3].numpy().T).astype(np.float32)
            origin = c2w[:3, 3].numpy()
            rays = np.column_stack([np.broadcast_to(origin, directions.shape), directions]).astype(np.float32)
            np.savez(destination/(str(i)+'-rays.npz'), rays=rays, pixels=pixels,
                world_to_camera=view.numpy(), grid_shape=xx.shape)
            rows.append(dict(index=i, name=name, rays=len(pixels)))
        (destination/'plan.json').write_text(json.dumps(dict(scene_id=sid, mesh=prep['source']['mesh'],
            views=rows, sampling='pixel grid every 8 pixels starting at (4,4), all selected views',
            camera='inverse native projection with half-pixel convention and each frame intrinsics',
            diagnostic_gt_only=True), indent=2))
    print('Fixed CPU ray plans ready', flush=True)


def raycast():
    import open3d as o3d
    for sid in SCENES:
        destination = OUT/sid
        record = json.loads((destination/'plan.json').read_text())
        # Do not consume plane_id, label_int or PLY comments as observations.
        mesh = o3d.io.read_triangle_mesh(record['mesh'])
        scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        for row in record['views']:
            out = destination/(str(row['index'])+'-hits.npz')
            if out.exists():
                raise FileExistsError(out)
            with np.load(destination/(str(row['index'])+'-rays.npz')) as data:
                rays = data['rays']
            answer = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
            np.savez_compressed(out, depth=answer['t_hit'].numpy(),
                faces=answer['primitive_ids'].numpy(), barycentric=answer['primitive_uvs'].numpy())
        print(json.dumps(dict(scene_id=sid, stage='mesh_hits_ready')), flush=True)


def compare(root=ROOT, out=OUT, scenes=SCENES, geometry_iteration=30000, ray_reference=None):
    import torch
    from plyfile import PlyData
    from category_priors.joint_instance.data import read_gaussians, read_cameras, _quaternion_rotation
    from category_priors.joint_instance.native_rendering import (
        read_reconstruction_camera_settings, camera_at_reconstruction_resolution, rasterize_native_gaussians)
    from category_priors.joint_instance.scannetpp_targets import taxonomy84, segment_memberships
    torch.set_num_threads(4)
    ray_reference = Path(ray_reference) if ray_reference is not None else out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'summary.json').exists():
        raise FileExistsError(out/'summary.json')
    summaries = {}
    for sid in scenes:
        destination = out/sid
        destination.mkdir(exist_ok=True)
        reference = ray_reference/sid
        record = json.loads((reference/'plan.json').read_text())
        scene_root = root/'scenes'/sid
        prep = json.loads((scene_root/'scene_preparation_manifest.json').read_text())
        geometry = scene_root/f'output_models/point_cloud/iteration_{geometry_iteration}/scene_point_cloud.ply'
        xyz, covariance, opacity, _ = read_gaussians(geometry)
        cloud = PlyData.read(geometry, mmap='r')['vertex']
        rotation = torch.from_numpy(_quaternion_rotation(np.column_stack([cloud[f'rot_{k}'] for k in range(4)])).copy())
        scales = torch.from_numpy(np.exp(np.column_stack([cloud[f'scale_{k}'] for k in range(3)])).copy())
        if not bool((scales > 0).all()) or not bool(torch.isfinite(scales).all()):
            raise ValueError('Cannot diagnose nonpositive/nonfinite Gaussian scales')
        with np.load(root/'targets'/(sid+'.npz')) as data:
            center_far = torch.from_numpy(data['correspondence_distance'] > .05)
            instance_ids = torch.from_numpy(data['instance_ids'])
        names, mapping, stuff = taxonomy84(Path(prep['official_train_list']).parent.parent)
        groups = json.loads(Path(prep['annotations']['instances']).read_text())['segGroups']
        membership, _, _ = segment_memberships(groups, names, mapping, stuff)
        segment_ids = np.asarray(json.loads(Path(prep['annotations']['segments']).read_text())['segIndices'])
        unique, inverse = np.unique(segment_ids, return_inverse=True)
        ids_by_segment = np.array([next(iter(membership[int(s)])) if len(membership.get(int(s), ())) == 1 else -1 for s in unique])
        vertex_ids = ids_by_segment[inverse]
        mesh = PlyData.read(record['mesh'], mmap='r', known_list_len={'face': {'vertex_indices': 3}})
        faces = np.asarray(mesh['face']['vertex_indices'])
        cameras = dict(read_cameras(scene_root/'fastRecon/dense/sparse/0'))
        settings = read_reconstruction_camera_settings(scene_root/'output_models')
        totals, view_results = {}, []
        for row in record['views']:
            i = row['index']
            with np.load(reference/(str(i)+'-rays.npz')) as data:
                rays, pixels, grid_shape, view = data['rays'], data['pixels'], data['grid_shape'], data['world_to_camera']
            with np.load(reference/(str(i)+'-hits.npz')) as data:
                mesh_depth, triangle_ids = data['depth'], data['faces']
            valid = np.isfinite(mesh_depth) & (mesh_depth > .2)
            pixel_labels = np.full(len(rays), -1, np.int64)
            face_ids = vertex_ids[faces[triangle_ids[valid]]]
            unanimous = (face_ids[:, 0] >= 0) & (face_ids == face_ids[:, :1]).all(axis=1)
            pixel_labels[np.flatnonzero(valid)[unanimous]] = face_ids[unanimous, 0]
            camera = camera_at_reconstruction_resolution(cameras[row['name']], settings)
            origin = torch.from_numpy(rays[:, :3])
            direction = torch.from_numpy(rays[:, 3:])
            depth = torch.from_numpy(np.where(valid, mesh_depth, 0))
            labels = torch.from_numpy(pixel_labels)
            valid_tensor = torch.from_numpy(valid)
            composite = torch.zeros(len(rays), 3)  # mass, center-Z sum, ray-peak-Z sum
            sums = {}

            def add(key, weights, condition=None):
                value = weights if condition is None else weights[condition]
                sums[key] = sums.get(key, 0.) + float(value.double().sum())

            def consume(ri, gi, weight):
                # Bounded edge blocks avoid creating full-pixel contribution graphs.
                for first in range(0, len(ri), 32768):
                    p, g, w = ri[first:first+32768], gi[first:first+32768], weight[first:first+32768]
                    ok = valid_tensor[p]
                    p, g, w = p[ok], g[ok], w[ok]
                    if not len(p):
                        continue
                    rot, scale = rotation[g], scales[g]
                    offset = xyz[g]-origin[p]
                    peak_z, surface_mahal_sq = ellipsoid_ray_geometry(offset, direction[p], rot, scale, depth[p])
                    center_z = (xyz[g]*torch.from_numpy(view[2, :3])).sum(-1)+float(view[2, 3])
                    far = center_far[g]
                    if not bool(torch.isfinite(peak_z).all()) or not bool(torch.isfinite(surface_mahal_sq).all()):
                        raise ValueError('Nonfinite geometry diagnostic')
                    composite.index_add_(0, p, torch.stack((w, w*center_z, w*peak_z), -1))
                    add('valid_mesh_mass', w)
                    add('far_center_mass', w, far)
                    add('far_center_surface_within_1sigma_mass', w, far & (surface_mahal_sq <= 1))
                    add('far_center_surface_within_3sigma_mass', w, far & (surface_mahal_sq <= 9))
                    add('far_center_peak_within_5cm_mass', w, far & ((peak_z-depth[p]).abs() <= .05))
                    add('center_depth_error_sum', w*(center_z-depth[p]).abs())
                    add('peak_depth_error_sum', w*(peak_z-depth[p]).abs())
                    known = labels[p] >= 0
                    labeled = instance_ids[g] >= 0
                    add('known_surface_label_mass', w, known)
                    add('known_surface_unlabeled_center_mass', w, known & ~labeled)
                    add('known_surface_labeled_center_mass', w, known & labeled)
                    add('known_surface_wrong_center_label_mass', w, known & labeled & (labels[p] != instance_ids[g]))
                    obj = labels[p] > 0
                    add('object_surface_label_mass', w, obj)
                    add('object_surface_unlabeled_center_mass', w, obj & ~labeled)
                    add('object_surface_wrong_center_label_mass', w, obj & labeled & (labels[p] != instance_ids[g]))

            rasterize_native_gaussians(xyz, covariance, opacity, [camera],
                pixel_coordinates=[torch.from_numpy(pixels)],
                principal_point_shift=settings['allow_principle_point_shift'], contribution_sink=consume)
            values = composite.numpy()
            covered = valid & (values[:, 0] > 0)
            z = values[:, 1:]/np.maximum(values[:, :1], 1e-30)
            per_view = dict(view=row['name'], sampled_pixels=len(rays), valid_mesh_pixels=int(valid.sum()),
                covered_pixels=int(covered.sum()), known_label_pixels=int((pixel_labels >= 0).sum()),
                center_depth_error_median=float(np.median(np.abs(z[covered, 0]-mesh_depth[covered]))),
                peak_depth_error_median=float(np.median(np.abs(z[covered, 1]-mesh_depth[covered]))),
                center_depth_outside_5cm_fraction=float(np.mean(np.abs(z[covered, 0]-mesh_depth[covered]) > .05)),
                peak_depth_outside_5cm_fraction=float(np.mean(np.abs(z[covered, 1]-mesh_depth[covered]) > .05)), sums=sums)
            np.savez_compressed(destination/(str(i)+'-comparison.npz'), pixels=pixels, grid_shape=grid_shape,
                mesh_depth=mesh_depth, center_depth=z[:, 0], peak_depth=z[:, 1], mass=values[:, 0], mesh_instance_ids=pixel_labels)
            view_results.append(per_view)
            for k, v in sums.items():
                totals[k] = totals.get(k, 0.)+v
            print(json.dumps(dict(scene_id=sid, view=i, stage='compared')), flush=True)
        mass, far = totals['valid_mesh_mass'], totals['far_center_mass']
        def ratio(numerator, denominator):
            return numerator/denominator if denominator > 0 else None
        summaries[sid] = dict(views=view_results, sums=totals,
            far_center_contribution_fraction=ratio(far,mass),
            far_center_surface_within_3sigma_fraction=ratio(totals['far_center_surface_within_3sigma_mass'],far),
            far_center_surface_within_1sigma_fraction=ratio(totals['far_center_surface_within_1sigma_mass'],far),
            far_center_peak_within_5cm_fraction=ratio(totals['far_center_peak_within_5cm_mass'],far),
            center_depth_mean_absolute_error=ratio(totals['center_depth_error_sum'],mass),
            peak_depth_mean_absolute_error=ratio(totals['peak_depth_error_sum'],mass),
            known_surface_unlabeled_fraction=ratio(totals['known_surface_unlabeled_center_mass'],totals['known_surface_label_mass']),
            wrong_label_fraction_among_labeled=ratio(totals['known_surface_wrong_center_label_mass'],totals['known_surface_labeled_center_mass']),
            object_surface_unlabeled_fraction=ratio(totals['object_surface_unlabeled_center_mass'],totals['object_surface_label_mass']),
            object_surface_wrong_label_fraction=ratio(totals['object_surface_wrong_center_label_mass'],totals['object_surface_label_mass']))
        (destination/'summary.json').write_text(json.dumps(summaries[sid], indent=2))
        del xyz, covariance, opacity, rotation, scales, cloud, mesh, faces
    (out/'summary.json').write_text(json.dumps(dict(scenes=summaries, targets_changed=False,
        protocol='fixed spatial grid, frozen geometry, original Talpha contributions; diagnostic training GT only',
        caveats=['Ray peak is a geometric diagnostic of the 3D ellipsoid, not a volumetric renderer or a proposed depth prediction.',
                 '1/3 sigma are descriptive extent checks, not new label thresholds.',
                 'Mesh label requires unanimous unambiguous triangle vertex membership; mixed boundaries stay unknown.',
                 'Current shared mesh provenance is code-supported but original mesh byte equality remains unverified.']), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['plan', 'raycast', 'compare'])
    stage = parser.parse_args().stage
    {'plan': plan, 'raycast': raycast, 'compare': compare}[stage]()
