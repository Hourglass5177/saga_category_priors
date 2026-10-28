"""Read-only CPU diagnosis of the frozen pilot; never changes fitted parameters.

Evaluation labels are used only to describe already frozen masks. Interventions
and oracle-membership checks are confined to official training scenes.
"""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from category_priors.joint_instance.data import load_scene, load_targets, read_manifest, taxonomy
from category_priors.joint_instance.evaluation import load_frozen_predictions, freeze_predictions, evaluate_predictions
from category_priors.joint_instance.observations import infer_training_role_labels, _coalesce_groups
from category_priors.joint_instance.rendering import project_memberships
from category_priors.joint_instance.training import load_model
from category_priors.joint_instance.types import InstanceState, SceneInput, RayBundle, ObservationGroup

BASE = Path('/saga-validation/joint-instance')
OUT = Path('/mnt/data/3dgs-research/outputs/joint-instance-failure-20261017')


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    print(name, flush=True)


def roles_summary(values):
    if not values:
        return {}
    x = torch.stack(list(values.values()))
    return dict(groups=len(x), mean=x.mean(0).tolist(), winner_counts=torch.bincount(x.argmax(1), minlength=4).tolist())


def confusion(ids, targets):
    """Exact counts, no fitted thresholds. Background includes wall/floor."""
    ids = ids.long()
    gt = targets.instance_ids
    k, j = int(ids.max()), len(targets.instance_classes)
    valid = gt >= 0
    table = torch.bincount(gt[valid] * (k + 1) + ids[valid], minlength=(j + 1) * (k + 1)).reshape(j + 1, k + 1)
    rows = []
    names = taxonomy()['class_names']
    for g in range(1, j + 1):
        n = int(table[g].sum())
        order = table[g, 1:].argsort(descending=True)[:3] + 1
        rows.append(dict(instance=g, class_name=names[int(targets.instance_classes[g-1])] if targets.instance_classes[g-1]>=0 else 'unknown',
                         points=n, background=int(table[g, 0]), best_slot=int(order[0]) if len(order) else None,
                         top_slots=[dict(slot=int(p), intersection=int(table[g,p]), slot_total=int(table[:,p].sum()),
                                         slot_wall_floor=int(table[0,p])) for p in order]))
    foreground = table[1:].sum()
    slots = []
    for p in range(1, k + 1):
        n = int(table[:,p].sum())
        if n:
            order = table[1:,p].argsort(descending=True)[:3]+1
            slots.append(dict(slot=p, labelled_points=n, wall_floor=int(table[0,p]),
                              top_objects=[dict(instance=int(g), points=int(table[g,p])) for g in order]))
    return dict(foreground_points=int(foreground), foreground_to_background=int(table[1:,0].sum()),
                foreground_recall=float(table[1:,1:].sum()/foreground) if foreground else None,
                predicted_foreground_labelled=int(table[:,1:].sum()), wall_floor_to_foreground=int(table[0,1:].sum()),
                objects=rows, slots=slots)


@torch.no_grad()
def inventory(manifest):
    models = {mode: load_model(BASE/'training'/mode/'checkpoint.pt')[0] for mode in ('generic','category')}
    total_counts = torch.zeros(4)
    for split in ('train','evaluation'):
        for row in manifest[split]:
            s = load_scene(row['input'])
            t = load_targets(row['target'])
            support = s.features[:,s.metadata['dense_support_index']] > 0
            mass = project_memberships(s.rays, torch.nn.functional.one_hot(t.instance_ids.clamp_min(0), len(t.instance_classes)+1).float() * (t.instance_ids>=0)[:,None])
            groups = []
            for g in s.observations:
                m = g.masks
                known = m @ mass[g.ray_indices].sum(-1)
                fg = m @ mass[g.ray_indices,1:]
                groups.append(dict(group=g.group_id, pixels=m.sum(-1).tolist(), labelled_mass=known.tolist(),
                                   best_object_mass=fg.max(-1).values.tolist()))
            per_object = []
            for j in range(1,len(t.instance_classes)+1):
                member=t.instance_ids==j
                visible=mass[:,j]
                per_object.append(dict(instance=j, gaussians=int(member.sum()), supported=int((member&support).sum()),
                                       visible_ray_mass=float(visible.sum()), positive_rays=int((visible>1e-6).sum())))
            report=dict(scene=s.scene_id,split=split,gaussians=len(s.xyz),feature_dim=s.features.shape[1],
                        support_fraction=float(support.float().mean()),foreground_support_fraction=float(support[t.instance_ids>0].float().mean()),
                        ray_count=s.rays.num_rays,edge_count=len(s.rays.weight),mean_residual=float(s.rays.residual.mean()),
                        gt_instances=len(t.instance_classes),target_ignore_fraction=float((t.instance_ids<0).float().mean()),
                        groups=groups,objects=per_object,metadata={k:v for k,v in s.metadata.items() if k!='ray_pixels'})
            if split=='train':
                labels=infer_training_role_labels(s,t)
                counts=torch.zeros(4)
                for g in _coalesce_groups(s.observations,8):
                    y=labels[g.group_id]
                    _, inverse, multiplicity=torch.unique(g.masks,dim=0,return_inverse=True,return_counts=True)
                    u=y.new_zeros((len(multiplicity),4)).index_add_(0,inverse,y)/multiplicity[:,None]
                    counts+=u.sum(0)
                total_counts+=counts
                report['unique_role_label_counts']=counts.tolist()
                report['noise_prior']={mode:float(model.observation_model.noise_prior) for mode,model in models.items()}
                report['role_prior_means']={mode:torch.cat([model.observation_model.role_log_priors(g.features).exp() for g in s.observations]).mean(0).tolist() for mode,model in models.items()}
            else:
                mapping=torch.from_numpy(np.load(row['mesh_mapping'])).long()
                mesh=load_targets(row['mesh_target'])
                report['mesh_unrepresented']=int((mapping<0).sum())
                for mode in ('generic','category'):
                    pred=load_frozen_predictions(BASE/'predictions'/mode/(s.scene_id+'.npz'))
                    ids=torch.zeros(len(mapping),dtype=torch.long)
                    ids[mapping>=0]=pred.instance_ids[mapping[mapping>=0]]
                    write(f'{s.scene_id}-{mode}-frozen-confusion.json',confusion(ids,mesh))
            write(f'{s.scene_id}-inventory.json',report)
            del s,t,mass
    write('calibration-counts.json',dict(counts=total_counts.tolist(),expected_noise=float((total_counts[3]+1)/(total_counts.sum()+4))))


@torch.no_grad()
def replay(manifest):
    for split in ('evaluation','train'):
        for row in manifest[split]:
            s=load_scene(row['input'])
            # These are retained until after the label-free forward; no target
            # object enters any model call on an evaluation scene.
            for mode in ('generic','category') if split=='evaluation' else ('generic',):
                start=time.time()
                model,ckpt=load_model(BASE/'training'/mode/'checkpoint.pt')
                model.observation_model.cache_prepared_groups=True
                trace=[]
                original=model.observation_model.evaluate
                def observed(scene,state):
                    result=original(scene,state)
                    ids=state.assignment.argmax(-1)
                    part=state.regions/state.assignment[:,1:,None].clamp_min(1e-30)
                    entropy=-(part*part.clamp_min(1e-30).log()).sum(-1)
                    item=dict(roles=roles_summary(result.role_posteriors),loss=float(result.loss),
                              object_message_mean_abs=float(result.object_messages.abs().mean()),
                              region_message_mean_abs=float(result.region_messages.abs().mean()),
                              foreground_fraction=float((ids>0).float().mean()),
                              active_slots=len(torch.unique(ids[ids>0])),
                              existence=state.existence_logits.sigmoid().tolist(),
                              region_entropy_weighted=float((entropy*state.assignment[:,1:]).sum()/state.assignment[:,1:].sum()))
                    trace.append(item)
                    return result
                model.observation_model.evaluate=observed
                state=model(s)
                pred=freeze_predictions(state,scene_id=s.scene_id,physical_scene_id=s.physical_scene_id,class_threshold=.5)
                raw=state.assignment.argmax(-1)
                report=dict(scene=s.scene_id,split=split,mode=mode,seconds=time.time()-start,trace=trace,
                            point_count=len(raw),rejected_point_count=int(((raw>0)&(pred.instance_ids==0)).sum()),
                            rejected_slots=torch.unique(raw[(raw>0)&(pred.instance_ids==0)]).tolist(),
                            raw_instances=len(torch.unique(raw[raw>0])),frozen_instances=len(torch.unique(pred.instance_ids[pred.instance_ids>0])))
                if split=='evaluation':
                    saved=load_frozen_predictions(BASE/'predictions'/mode/(s.scene_id+'.npz'))
                    report['cpu_frozen_agreement']=float((saved.instance_ids==pred.instance_ids).float().mean())
                    report['confusion']=confusion(pred.instance_ids,load_targets(row['target']))
                else:
                    t=load_targets(row['target'])
                    report['confusion']=confusion(pred.instance_ids,t)
                    report['metrics']=evaluate_predictions(pred,t)
                    labels=infer_training_role_labels(s,t)
                    role_table=torch.zeros(4,4)
                    final=original(s,state)
                    for g in s.observations:
                        if g.group_id in final.diagnostics['alternative_role_posteriors']:
                            a=final.diagnostics['alternative_role_posteriors'][g.group_id]
                            y=labels[g.group_id]
                            valid=y.sum(-1)>0
                            role_table+=y[valid].T@a[valid]
                    report['train_label_vs_posterior_mass']=role_table.tolist()
                write(f'{s.scene_id}-{mode}-replay.json',report)
                del state,model,ckpt
            del s


@torch.no_grad()
def mechanisms(manifest):
    # Fixed, structural counterexample: one exact object mask, no class tuning.
    model, _ = load_model(BASE/'training/generic/checkpoint.pt')
    synthetic=[]
    for area in (0.03125, 0.25, 0.5):
        n=512
        mask=(torch.arange(n)<int(n*area)).float()[None]
        g=ObservationGroup('exact-mask','view',torch.arange(n),mask,torch.tensor([[area,.01,.01,0,.5,.5,.1,1.]]))
        for k in (1, 14, 32):
            a=torch.zeros(n,k+1); a[:,0]=1; a[:int(n*area),0]=0; a[:int(n*area),1]=1
            regions=a[:,1:,None].expand(-1,-1,4)/4
            scene=SceneInput('synthetic','synthetic',torch.zeros(n,3),torch.zeros(n,1),
                RayBundle(torch.arange(n),torch.arange(n),torch.ones(n),torch.zeros(n),torch.zeros(n,dtype=torch.long)),[g])
            state=InstanceState(a,regions,torch.zeros(k,200),torch.zeros(k),torch.zeros(k,32),torch.zeros(k,4,32))
            result=model.observation_model.evaluate(scene,state)
            synthetic.append(dict(area=area,capacity=k,prior=model.observation_model.role_log_priors(g.features).exp().tolist(),
                                  posterior=roles_summary(result.role_posteriors),loss=float(result.loss)))
    write('exact-mask-counterexample.json',synthetic)
    for row in manifest['train']:
        s=load_scene(row['input']);t=load_targets(row['target'])
        model,_=load_model(BASE/'training/generic/checkpoint.pt')
        model.observation_model.cache_prepared_groups=True
        message_norms=[]
        pooled_norms=[]
        handle=model.object_observation.register_forward_hook(lambda module,inputs,output: message_norms.append(float(output.norm(dim=-1).mean())))
        original_pool=model._pool
        def pool(*args,**kwargs):
            values=original_pool(*args,**kwargs)
            pooled_norms.append(float(values[0].norm(dim=-1).mean()))
            return values
        model._pool=pool
        initial=model(s)
        baseline=freeze_predictions(initial,scene_id=s.scene_id,physical_scene_id=s.physical_scene_id)
        initial_metrics=evaluate_predictions(baseline,t)
        # Detach and release the dense state before the next serial forward.
        del initial
        handle.remove()
        model._pool=original_pool
        observation_model=model.observation_model
        model.observation_model=None
        state=model(s)
        no_observation=freeze_predictions(state,scene_id=s.scene_id,physical_scene_id=s.physical_scene_id)
        ablated_metrics=evaluate_predictions(no_observation,t)
        report=dict(scene=s.scene_id,split='train',intervention='zero_observation_messages_same_weights',
                    changed_points=int((baseline.instance_ids!=no_observation.instance_ids).sum()),points=len(baseline.instance_ids),
                    baseline_miou=initial_metrics['mean_matched_iou'],without_observation_miou=ablated_metrics['mean_matched_iou'],
                    observation_encoded_message_norms=message_norms,pooled_feature_norms=pooled_norms)
        del state
        model.observation_model=observation_model
        # Training-GT oracle is a measurement instrument, never saved as a
        # prediction or supplied on evaluation scenes. All unknowns stay unknown.
        k=model.config.num_objects
        a=torch.nn.functional.one_hot(t.instance_ids.clamp_min(0),k+1).float()
        regions=a[:,1:,None].expand(-1,-1,4)/4
        state=InstanceState(a,regions,torch.zeros(k,200),torch.zeros(k),torch.zeros(k,32),torch.zeros(k,4,32))
        result=observation_model.evaluate(s,state)
        labels=infer_training_role_labels(s,t)
        table=torch.zeros(4,4); winners=torch.zeros(4,4)
        noise_background=[]
        projected=project_memberships(s.rays,a*(t.instance_ids>=0)[:,None])
        for g in s.observations:
            if g.group_id not in result.diagnostics['alternative_role_posteriors']: continue
            posterior=result.diagnostics['alternative_role_posteriors'][g.group_id]
            y=labels[g.group_id]; valid=y.sum(-1)>0
            table+=y[valid].T@posterior[valid]
            winners+=y[valid].T@torch.nn.functional.one_hot(posterior[valid].argmax(-1),4).float()
            marked=y[:,3]>0
            if marked.any():
                local=projected[g.ray_indices]
                p=g.masks[marked]
                bg=(p@local[:,0])/(p@local.sum(-1)).clamp_min(1e-8)
                noise_background.extend(bg.tolist())
        report['oracle_role_posteriors']=roles_summary(result.role_posteriors)
        report['training_role_vs_oracle_posterior_mass']=table.tolist()
        report['training_role_vs_oracle_winner_counts']=winners.tolist()
        report['noise_label_background_quantiles']=np.quantile(noise_background,[0,.25,.5,.75,1]).tolist()
        report['noise_label_wall_floor_dominant_fraction']=float(np.mean(np.asarray(noise_background)>=.8))
        write(f'{s.scene_id}-mechanisms.json',report)
        del s,t,model,state,a,regions,projected


@torch.no_grad()
def omissions(manifest):
    # Decompose the existing output rule; no alternative threshold is selected.
    for row in manifest['evaluation']:
        s=load_scene(row['input'])
        mapping=torch.from_numpy(np.load(row['mesh_mapping'])).long()
        for mode in ('generic','category'):
            model,_=load_model(BASE/'training'/mode/'checkpoint.pt')
            model.observation_model.cache_prepared_groups=True
            state=model(s)
            raw=state.assignment.argmax(-1)
            pred=freeze_predictions(state,scene_id=s.scene_id,physical_scene_id=s.physical_scene_id,class_threshold=.5)
            a=torch.zeros(len(mapping),dtype=torch.long); b=a.clone();valid=mapping>=0
            a[valid]=raw[mapping[valid]];b[valid]=pred.instance_ids[mapping[valid]]
            target=load_targets(row['mesh_target'])
            gt=target.instance_ids
            foreground=gt>0
            unsupported=torch.zeros(len(mapping),dtype=torch.bool)
            unsupported[valid]=s.features[mapping[valid],s.metadata['dense_support_index']]==0
            report=dict(scene=s.scene_id,mode=mode,total_gt_foreground=int(foreground.sum()),
                missing_reconstruction=int((foreground&~valid).sum()),
                decoder_background=int((foreground&valid&(a==0)).sum()),
                existence_rejection=int((foreground&(a>0)&(b==0)).sum()),
                retained_foreground=int((foreground&(b>0)).sum()),
                support_groups={})
            for name,selection in [('supported',~unsupported&valid),('unsupported',unsupported&valid)]:
                mask=foreground&selection
                report['support_groups'][name]=dict(points=int(mask.sum()),retained=int((mask&(b>0)).sum()))
            write(f'{s.scene_id}-{mode}-omissions.json',report)
            del model,state
        del s


@torch.no_grad()
def frozen(manifest):
    for row in manifest['evaluation']:
        sid=row['scene_id']; mapping=torch.from_numpy(np.load(row['mesh_mapping'])).long()
        target=load_targets(row['mesh_target'])
        pred=load_frozen_predictions(BASE/'original-b0'/(sid+'.npz'))
        ids=torch.zeros(len(mapping),dtype=torch.long);ids[mapping>=0]=pred.instance_ids[mapping[mapping>=0]]
        write(f'{sid}-B0-frozen-confusion.json',confusion(ids,target))
        # Verify imported B0 and the new model input use identical geometry order.
        from plyfile import PlyData
        b0=json.loads((BASE/'original-b0/import.json').read_text())['scenes'][sid]
        s=load_scene(row['input'])
        v=PlyData.read(b0['point_cloud'])['vertex']
        xyz=np.column_stack([v[c] for c in ('x','y','z')])
        write(f'{sid}-geometry-order.json',dict(same_shape=xyz.shape==s.xyz.shape,
              maximum_coordinate_difference=float(np.max(np.abs(xyz-s.xyz.numpy()))),points=len(xyz)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['inventory','replay','mechanisms','frozen','omissions'],required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    manifest=read_manifest(BASE/'manifest.json')
    globals()[args.stage](manifest)
