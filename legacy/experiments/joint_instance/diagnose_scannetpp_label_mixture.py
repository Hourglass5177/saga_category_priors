"""Diagnostic GT upper bound for one fixed instance identity per Gaussian.

Never writes training targets. A Gaussian that contributes to different known
surface identities cannot agree with them all through any one fixed label.
The bound uses only the fixed sampled pixels, not unseen views or official AP.
"""
import json
from pathlib import Path
import numpy as np
import torch

from category_priors.joint_instance.data import read_gaussians, read_cameras
from category_priors.joint_instance.native_rendering import (
    read_reconstruction_camera_settings, camera_at_reconstruction_resolution,
    rasterize_native_gaussians)

ROOT=Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')
OUT=ROOT/'alignment-review/label-mixture'


def score_votes(votes, centers):
    total=votes.sum(-1)
    best,identity=votes.max(-1)
    known=centers>=0
    correct=torch.zeros(len(centers),dtype=votes.dtype)
    positions=torch.where(known)[0]
    correct[known]=votes[positions,centers[known]]
    mass=float(total.sum())
    if mass<=0:
        raise ValueError('No known reference surface contributions')
    return dict(known_surface_mass=mass,
        current_unlabeled_fraction=float(total[~known].sum())/mass,
        current_wrong_label_fraction=float((total[known]-correct[known]).sum())/mass,
        unavoidable_single_label_disagreement_fraction=float((total-best).sum())/mass,
        current_correct_fraction=float(correct.sum())/mass,
        best_possible_correct_fraction=float(best.sum())/mass,
        diagnostic_relabeling_gain_fraction=float((best-correct).sum())/mass), total,best,identity


def held_out_view_score(votes, views):
    """Choose each Gaussian identity without any labels from the tested view."""
    total_mass, supported_mass, correct_mass = 0., 0., 0.
    per_view=[]
    for path in views:
        with np.load(path) as d:
            keys=torch.from_numpy(d['keys'])
            weights=torch.from_numpy(d['weights'])
        gi,labels=keys//votes.shape[1],keys%votes.shape[1]
        unique,inverse=torch.unique(gi,return_inverse=True)
        other=votes[unique].clone()
        other.index_put_((inverse,labels),-weights,accumulate=True)
        # Only cancellation roundoff is discarded, not weak observations.
        if bool((other < -1e-9).any()):
            raise ValueError('Per-view votes exceed aggregate votes')
        other.clamp_min_(0)
        tolerance=64*torch.finfo(other.dtype).eps*votes[unique].sum(-1)
        support=other.sum(-1)>tolerance
        prediction=other.argmax(-1)
        supported=support[inverse]
        correct=supported & (prediction[inverse]==labels)
        mass=float(weights.sum());covered=float(weights[supported].sum());right=float(weights[correct].sum())
        total_mass+=mass;supported_mass+=covered;correct_mass+=right
        per_view.append(dict(view=path.stem,total_mass=mass,other_view_supported_mass=covered,correct_mass=right))
    return dict(other_view_support_fraction=supported_mass/total_mass,
                held_out_correct_fraction_among_supported=correct_mass/supported_mass if supported_mass else None,
                held_out_correct_fraction_all=correct_mass/total_mass,views=per_view,
                scope='Each of the 8 training views held out once; GT identity chosen only from the other 7; still a diagnostic oracle, not automatic supervision')


def main(cross_view=False):
    torch.set_num_threads(4)
    tiny=torch.tensor([[8.,2.],[1.,9.],[4.,6.]],dtype=torch.float64)
    test,*_=score_votes(tiny,torch.tensor([0,-1,0]))
    assert abs(test['unavoidable_single_label_disagreement_fraction']-7/30)<1e-12
    assert abs(test['current_correct_fraction']-12/30)<1e-12
    OUT.mkdir(exist_ok=True)
    summary_name='cross-view-summary.json' if cross_view else 'summary.json'
    if (OUT/summary_name).exists():
        raise FileExistsError('Label mixture diagnostic already complete')
    results={}
    for variant,base,iteration in [('original',ROOT,30000),('fixed_centers',ROOT/'position-control/fixed_centers',5001)]:
        for sid in ('00777c41d4','00a231a370'):
            key=variant+'/'+sid
            destination=OUT/variant/sid
            destination.mkdir(parents=True,exist_ok=True)
            if (destination/summary_name).exists():
                results[key]=json.loads((destination/summary_name).read_text());continue
            scene_root=base/'scenes'/sid
            xyz,covariance,opacity,_=read_gaussians(scene_root/f'output_models/point_cloud/iteration_{iteration}/scene_point_cloud.ply')
            count=json.loads((base/'targets'/(sid+'.json')).read_text())['foreground_objects']
            with np.load(base/'targets'/(sid+'.npz')) as data:
                centers=torch.from_numpy(data['instance_ids'].copy())
            # At most 6.2 GB CPU memory for the 5.35M x 143 original scene;
            # no GPU or point/instance truncation, one scene at a time.
            votes=torch.zeros((len(xyz),count+1),dtype=torch.float64)
            reference=ROOT/'alignment-review/surface-diagnosis'/sid
            record=json.loads((reference/'plan.json').read_text())
            settings=read_reconstruction_camera_settings(scene_root/'output_models')
            cameras=dict(read_cameras(scene_root/'fastRecon/dense/sparse/0'))
            view_files=[]
            for view in record['views']:
                i=view['index']
                with np.load(reference/(str(i)+'-comparison.npz')) as d:
                    labels=torch.from_numpy(d['mesh_instance_ids'].copy())
                    pixels=torch.from_numpy(d['pixels'].copy())
                pieces=[]
                def consume(ri,gi,weight):
                    selected=labels[ri]>=0
                    votes.index_put_((gi[selected],labels[ri[selected]]),weight[selected].double(),accumulate=True)
                    if cross_view:
                        pieces.append(((gi[selected]*(count+1)+labels[ri[selected]]).numpy(),weight[selected].numpy()))
                camera=camera_at_reconstruction_resolution(cameras[view['name']],settings)
                rasterize_native_gaussians(xyz,covariance,opacity,[camera],pixel_coordinates=[pixels],
                    principal_point_shift=settings['allow_principle_point_shift'],contribution_sink=consume)
                if cross_view:
                    keys,inverse=np.unique(np.concatenate([v[0] for v in pieces]),return_inverse=True)
                    weights=np.bincount(inverse,weights=np.concatenate([v[1] for v in pieces]).astype(np.float64))
                    path=destination/f'view-{i}.npz'
                    np.savez_compressed(path,keys=keys,weights=weights);view_files.append(path)
                    del pieces,keys,inverse,weights
                print(json.dumps(dict(variant=variant,scene=sid,view=i,stage='accumulated')),flush=True)
            result,total,best,identity=score_votes(votes,centers)
            if cross_view:
                result['cross_view']=held_out_view_score(votes,view_files)
            result.update(variant=variant,scene_id=sid,points=len(xyz),objects_retained=count,
                seen_gaussians=int((total>0).sum()),scope='all known reference surfaces including background; fixed 8-view spatial pixels',
                diagnostic_gt_only=True,training_targets_changed=False,
                caveat='An upper bound for sampled contributions, not an automatic relabeling method or a full-scene segmentation score.')
            seen=total>0
            if not cross_view:
                np.savez_compressed(destination/'diagnostic-only-per-gaussian.npz',indices=torch.where(seen)[0].numpy(),
                    dominant_id=identity[seen].numpy(),purity=(best[seen]/total[seen]).numpy(),mass=total[seen].numpy())
            (destination/summary_name).write_text(json.dumps(result,indent=2))
            results[key]=result
            del votes,xyz,covariance,opacity,total,best,identity,centers
            print(json.dumps(result),flush=True)
    (OUT/summary_name).write_text(json.dumps(dict(results=results,targets_changed=False,
        interpretation='1-best_possible_correct_fraction is disagreement unavoidable for any fixed single label on these accepted contributions; remaining gap is potentially relabelable only in this diagnostic oracle.'),indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--cross-view',action='store_true')
    main(parser.parse_args().cross_view)
