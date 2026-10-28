"""Training GT at exact sampled image rays, separate from automatic image evidence.

The model predicts physical sums of all Gaussian memberships. No winner label
is assigned to a Gaussian from these reference rays. Disagreement between views
therefore remains in the objective instead of being hidden by a majority vote.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')
OUT=ROOT/'learning/surface-targets'
SCENES=('00777c41d4','00a231a370')


def plan(grid=False):
    import torch
    from category_priors.joint_instance.data import read_cameras
    from category_priors.joint_instance.native_rendering import (
        read_reconstruction_camera_settings,camera_at_reconstruction_resolution,native_camera_matrices)
    torch.set_num_threads(4)
    for sid in SCENES:
        destination=OUT/sid
        destination.mkdir(parents=True,exist_ok=True)
        if (destination/'plan.json').exists():
            raise FileExistsError(destination/'plan.json')
        source=ROOT/'inputs-full-image'/(sid+'.npz')
        with np.load(source) as d:
            metadata=json.loads(str(d['metadata']))['metadata']
            view_ids=d['rays_view_index']
        root=ROOT/'scenes'/sid
        preparation=json.loads((root/'scene_preparation_manifest.json').read_text())
        settings=read_reconstruction_camera_settings(root/'output_models')
        cameras=dict(read_cameras(root/'fastRecon/dense/sparse/0'))
        pixels=np.asarray(metadata['ray_pixels'],np.float32)
        if grid:
            rows=[];ids=[]
            for i,(w,h) in enumerate(metadata['view_image_sizes']):
                yy,xx=np.meshgrid(np.arange(4,h,8),np.arange(4,w,8),indexing='ij')
                rows.append(np.column_stack((xx.ravel(),yy.ravel())))
                ids.append(np.full(xx.size,i,np.int64))
            pixels=np.concatenate(rows).astype(np.float32)
            view_ids=np.concatenate(ids)
        rays=np.zeros((len(pixels),6),np.float32)
        for i,name in enumerate(metadata['views']):
            camera=camera_at_reconstruction_resolution(cameras[name],settings)
            view,projection,_,_=native_camera_matrices(camera,
                principal_point_shift=settings['allow_principle_point_shift'])
            c2w=torch.linalg.inv(view)
            p_camera=projection@c2w
            selected=view_ids==i
            ndc=(pixels[selected]*2+1)/[camera.width,camera.height]-1
            local=np.column_stack([(ndc[:,0]-float(p_camera[0,2]))/float(p_camera[0,0]),
                (ndc[:,1]-float(p_camera[1,2]))/float(p_camera[1,1]),np.ones(selected.sum())])
            rays[selected,:3]=c2w[:3,3].numpy()
            rays[selected,3:]=local@c2w[:3,:3].numpy().T
        np.savez(destination/'rays.npz',rays=rays,pixels=pixels,view_index=view_ids)
        record=dict(scene_id=sid,input=str(source),mesh=preparation['source']['mesh'],
            preparation=preparation,views=metadata['views'],rays=len(rays),
            purpose='Explicit training GT supervision only; never automatic observations or hard Gaussian labels',
            camera='Actual native projection, half pixel, independent per-frame camera',
            geometry_changed=False,center_distance_threshold_changed=False,
            objective='Marginal label-set likelihood of physical projected memberships; unknown rays ignored, all contributors retained')
        (destination/'plan.json').write_text(json.dumps(record,indent=2))
        print(json.dumps(dict(scene=sid,stage='surface_target_rays_planned',rays=len(rays))),flush=True)


def contributions():
    import torch
    from category_priors.joint_instance.data import read_gaussians,read_cameras
    from category_priors.joint_instance.native_rendering import (
        read_reconstruction_camera_settings,camera_at_reconstruction_resolution,rasterize_native_gaussians)
    torch.set_num_threads(4)
    for sid in SCENES:
        destination=OUT/sid
        path=destination/'contributions.npz'
        if path.exists():
            raise FileExistsError(path)
        record=json.loads((destination/'plan.json').read_text())
        root=ROOT/'scenes'/sid
        xyz,covariance,opacity,_=read_gaussians(root/'output_models/point_cloud/iteration_30000/scene_point_cloud.ply')
        settings=read_reconstruction_camera_settings(root/'output_models')
        camera_map=dict(read_cameras(root/'fastRecon/dense/sparse/0'))
        with np.load(destination/'rays.npz') as d:
            pixels,views=d['pixels'],d['view_index']
        cameras=[];coordinates=[]
        for i,name in enumerate(record['views']):
            camera=camera_at_reconstruction_resolution(camera_map[name],settings)
            camera.view_index=i
            cameras.append(camera);coordinates.append(torch.from_numpy(pixels[views==i]))
        rays=rasterize_native_gaussians(xyz,covariance,opacity,cameras,pixel_coordinates=coordinates,
            principal_point_shift=settings['allow_principle_point_shift'])
        np.savez_compressed(path,**{k:v.numpy() for k,v in vars(rays).items()})
        print(json.dumps(dict(scene=sid,stage='additional_supervision_contributions_ready',rays=rays.num_rays,edges=len(rays.weight))),flush=True)


def raycast():
    import open3d as o3d
    from plyfile import PlyData
    from category_priors.joint_instance.scannetpp_targets import taxonomy84,segment_memberships
    for sid in SCENES:
        destination=OUT/sid
        output=OUT/(sid+'.npz')
        if output.exists():
            raise FileExistsError(output)
        record=json.loads((destination/'plan.json').read_text())
        prep=record['preparation']
        names,mapping,stuff=taxonomy84(Path(prep['official_train_list']).parent.parent)
        groups=json.loads(Path(prep['annotations']['instances']).read_text())['segGroups']
        segments=np.asarray(json.loads(Path(prep['annotations']['segments']).read_text())['segIndices'])
        membership,objects,_=segment_memberships(groups,names,mapping,stuff)
        mesh=PlyData.read(record['mesh'],mmap='r',known_list_len={'face':{'vertex_indices':3}})
        vertices=np.column_stack([mesh['vertex'][a] for a in ('x','y','z')]).astype(np.float32)
        faces=np.asarray(mesh['face']['vertex_indices']).astype(np.uint32)
        if len(vertices)!=len(segments):
            raise ValueError('Mesh vertex/annotation domains disagree')
        scene=o3d.t.geometry.RaycastingScene(nthreads=4)
        scene.add_triangles(o3d.core.Tensor(vertices),o3d.core.Tensor(faces))
        with np.load(destination/'rays.npz') as data:
            rays,pixels,view_index=data['rays'],data['pixels'],data['view_index']
        hits=scene.cast_rays(o3d.core.Tensor(rays),nthreads=4)
        depth=hits['t_hit'].numpy()
        triangle=hits['primitive_ids'].numpy()
        strict=np.full(len(rays),-1,np.int64)
        weights=np.zeros(len(rays),np.float32)
        unknown=np.ones(len(rays),bool)
        offsets=[0];allowed=[]
        for i in range(len(rays)):
            candidates=set()
            if np.isfinite(depth[i]) and depth[i]>.2:
                labels=[membership.get(int(segments[v]),set()) for v in faces[triangle[i]]]
                candidates=set().union(*labels)
                # Keep every boundary/overlap alternative. If any vertex is unknown,
                # the union cannot rule out another identity and receives no loss.
                unknown[i]=not all(labels)
                if candidates and not unknown[i]:
                    weights[i]=1
                    if len(candidates)==1:
                        strict[i]=next(iter(candidates))
            allowed.extend(sorted(candidates));offsets.append(len(allowed))
        offsets=np.asarray(offsets,np.int64);allowed=np.asarray(allowed,np.int64)
        classes=np.asarray([o['class_id'] for o in objects],np.int64)
        old=json.loads((ROOT/'targets'/(sid+'.json')).read_text())
        if len(classes)!=old['foreground_objects'] or any(a['annotation_id']!=b['annotation_id'] for a,b in zip(objects,old['objects'])):
            raise ValueError('Full original object table changed')
        np.savez_compressed(output,instance_ids=strict,instance_classes=classes,weights=weights,
            allowed_instance_offsets=offsets,allowed_instance_ids=allowed,contains_unknown=unknown,
            pixels=pixels,view_index=view_index,mesh_depth=depth)
        supported=set()
        for i in np.flatnonzero(weights):
            supported.update(allowed[offsets[i]:offsets[i+1]])
        summary=dict(scene_id=sid,objects=len(classes),unknown_class_objects=int((classes<0).sum()),
            rays=len(rays),supervised_rays=int(weights.sum()),ambiguous_supervised_rays=int(((np.diff(offsets)>1)&(weights>0)).sum()),
            unknown_rays=int((weights==0).sum()),objects_without_sampled_surface_support=[i for i in range(1,len(classes)+1) if i not in supported],
            all_objects_retained=True,gt_used_only_for_training_loss=True,gaussian_labels_written=False,
            cross_view_policy='Different views retain separate surface targets; no diagnostic vote/oracle is copied to any Gaussian',
            membership_policy='All known triangle vertex alternatives, no cardinality cap; any unknown corner makes supervision unknown')
        output.with_suffix('.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','raycast','contributions'])
    parser.add_argument('--grid',action='store_true')
    args=parser.parse_args()
    if args.grid:
        OUT=ROOT/'learning/surface-targets-grid'
    if args.stage=='plan':
        plan(args.grid)
    else:
        {'raycast':raycast,'contributions':contributions}[args.stage]()
