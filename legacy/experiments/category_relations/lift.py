"""Original normalized T-alpha/G2 measurements and same-UID scene updates."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from .common import OUTPUT, SCENES, ARMS, read, write, freeze_json, view_folder, slug


def load_assets(manifest, sid):
    from category_priors.object_verification.frozen_scene import FrozenSceneAssets
    binding = manifest['bindings'][sid]
    return FrozenSceneAssets.load(binding['spec']['path'], binding['assets']['path'])


def visibility(root):
    """Fill only missing construction-camera caches before input freezing."""
    from PIL import Image
    import torch
    from category_priors.object_verification.frozen_scene import NativeMeasurementRenderer
    pending = read(root/'preparation-pending.json')
    for sid in SCENES:
        missing = pending['pending_contributor_camera_uids'][sid]
        if not missing:
            continue
        assets = load_assets(pending, sid)
        renderer = NativeMeasurementRenderer(assets)
        cameras = {camera.uid:camera for camera in assets.cameras}
        for uid in missing:
            dest = root/'contributors'/sid/(slug(uid)+'.npz')
            if dest.exists():
                continue
            camera = cameras[uid]
            rgb = np.asarray(Image.open(camera.image_path).convert('RGB'))
            ids, maximum, opacity = renderer.contributors(camera,rgb)
            dest.parent.mkdir(parents=True,exist_ok=True)
            temporary = dest.with_suffix('.partial.npz')
            np.savez_compressed(temporary, ids=ids, maximum=maximum, opacity=opacity)
            temporary.replace(dest)
            print('visibility',uid,flush=True)
        del renderer, assets
        torch.cuda.empty_cache()


def measure(root):
    import torch
    from category_priors.object_verification.frozen_scene import NativeMeasurementRenderer
    from category_priors.effective_repair_core import g2_members
    from .runner import failure, progress
    manifest = read(root/'manifest.json')
    objects = read(root/'objects.json')['objects']
    completed = 0
    for sid in SCENES:
        assets = load_assets(manifest,sid)
        renderer = NativeMeasurementRenderer(assets)
        cameras = {camera.uid:camera for camera in assets.cameras}
        count = len(assets.xyz_scene)
        for obj in [obj for obj in objects if obj['scene_id']==sid]:
            for arm in ARMS:
                folder = root/'members'/arm/sid/slug(obj['uid'])
                if (folder/'result.json').exists():
                    continue
                sums = np.zeros((4,count),np.float64)  # target, external, conflict, observed
                target_any = np.zeros(count,bool)
                external_any = np.zeros(count,bool)
                traces = []
                for view in obj['views']:
                    uid = view['camera_uid']
                    refined = view_folder(root,'refined/'+arm,obj['uid'],uid)
                    cache = folder/'views'/(slug(uid)+'.npz')
                    try:
                        if cache.exists():
                            with np.load(cache,allow_pickle=False) as z:
                                ids, masses = z['ids'],z['masses']
                                pos, neg = z['target_ids'],z['external_ids']
                        else:
                            with np.load(refined/'masks.npz',allow_pickle=False) as z:
                                masks = np.stack([z['target'],z['external'],z['conflict']]).astype(bool)
                            if masks.shape[1:] != (cameras[uid].height,cameras[uid].width):
                                raise ValueError('Refined mask coordinates differ from original RGB')
                            observed = np.any(masks,axis=0)
                            if observed.any():
                                measurement = renderer.alpha(cameras[uid], masks, observed)
                                all_mass = np.vstack([measurement.inside_mass,measurement.visible_mass])
                                # Accepted numerical roundoff is clipped at extraction only.
                                all_mass = np.maximum(all_mass,0.)
                                ids = np.flatnonzero(np.any(all_mass>0,axis=0))
                                masses = all_mass[:,ids]
                                pos = g2_members(all_mass[0:1],all_mass[3:4])['members']
                                neg = g2_members(all_mass[1:2],all_mass[3:4])['members']
                            else:
                                ids=np.empty(0,np.int64); masses=np.empty((4,0),np.float64)
                                pos=neg=np.empty(0,np.int64)
                            cache.parent.mkdir(parents=True,exist_ok=True)
                            temporary=cache.with_suffix('.partial.npz')
                            np.savez_compressed(temporary,ids=ids,masses=masses,target_ids=pos,external_ids=neg)
                            temporary.replace(cache)
                        sums[:,ids] += masses
                        target_any[pos]=True; external_any[neg]=True
                        traces.append(dict(camera_uid=uid,status='complete',sparse_gaussians=len(ids)))
                    except Exception as error:
                        failure(folder/'views'/(slug(uid)+'-failure.json'), error, camera_uid=uid)
                        traces.append(dict(camera_uid=uid,status='failed',error=repr(error)))
                target=g2_members(sums[0:1],sums[3:4])['members']
                external=g2_members(sums[1:2],sums[3:4])['members']
                # Direct contradictory pixels and independently confirmed opposing
                # views abstain even if another view dominates the pooled ratio.
                conflicts=np.union1d(g2_members(sums[2:3],sums[3:4])['members'],
                                     np.flatnonzero(target_any & external_any))
                target=np.union1d(target,conflicts); external=np.union1d(external,conflicts)
                folder.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(folder/'members.npz',target=target,external=external,conflicts=conflicts)
                failed_views = sum(trace['status'] == 'failed' for trace in traces)
                status = ('no_observation' if not traces else 'failed' if failed_views == len(traces)
                          else 'partial_failure' if failed_views else 'complete')
                write(folder/'result.json',dict(uid=obj['uid'],arm=arm,scene_id=sid,views=traces,
                    target_count=len(target),external_count=len(external),conflict_count=len(conflicts),
                    status=status, failed_view_count=failed_views,
                    point_count=count,renderer=renderer.identity))
            completed += 1
            progress(root,'measure',completed,len(objects))
        del renderer, assets
        torch.cuda.empty_cache()


def assemble(root):
    from category_priors.category_relations import apply_scene_deltas
    manifest=read(root/'manifest.json')
    objects=read(root/'objects.json')['objects']
    if read(root/'sources.json')['c0_count'] != 374:
        raise ValueError('C0 denominator changed')
    for sid in SCENES:
        baseline=read(root/'scenes'/'B0'/sid/'scene.json')
        for arm in ARMS:
            proposals=[]
            for obj in [obj for obj in objects if obj['scene_id']==sid]:
                folder=root/'members'/arm/sid/slug(obj['uid'])
                info=read(folder/'result.json')
                if info['point_count'] != len(baseline['point_labels']):
                    raise ValueError('Gaussian label sequence length mismatch')
                with np.load(folder/'members.npz',allow_pickle=False) as z:
                    proposals.append(dict(uid=obj['uid'],source_uids=obj['source_uids'],
                        confirmed_target=z['target'],confirmed_external=z['external'],
                        **{'class':obj['class'] or 'unknown','score':obj['score'] if obj['score'] is not None else 0.}))
            output=apply_scene_deltas(baseline,proposals,scene_id=sid)
            output['payload'].update(scene_id=sid,arm=arm)
            for row in output['payload']['instances'].values():
                row['uid']=row['object_uid']
            freeze_json(root/'scenes'/arm/sid/'scene.json',output['payload'])
            write(root/'scenes'/arm/sid/'writeback.json',dict(summary=output['summary'],objects=output['objects']))
    # Every scene is written before the only flag that permits annotation reads.
    for arm in ('B0','legacy_B_initial',*ARMS):
        for sid in SCENES:
            if not (root/'scenes'/arm/sid/'scene.json').exists():
                raise ValueError('Incomplete paired prediction grid')
    manifest['predictions_complete']=True
    write(root/'manifest.json',manifest)
    write(root/'predictions-complete.json',dict(complete=True,arms=list(ARMS),scenes=list(SCENES),
        c0_count=374,source_count=read(root/'objects.json')['source_count'],object_count=len(objects)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--stage',required=True,choices=['visibility','measure','assemble'])
    args=parser.parse_args()
    from .memory import profile_memory
    with profile_memory(args.stage):
        {'visibility':visibility,'measure':measure,'assemble':assemble}[args.stage](args.output)


if __name__=='__main__':
    main()
