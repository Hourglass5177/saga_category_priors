"""Two-scene learning validation on physical surface projections, all objects retained."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import time
import numpy as np
import torch

from category_priors.joint_instance.data import load_scene,load_targets
from category_priors.joint_instance.evaluation import FrozenPredictions,evaluate_predictions,save_frozen_predictions
from category_priors.joint_instance.model import JointInstanceConfig,JointInstanceModel
from category_priors.joint_instance.observations import ObservationRoleModel,infer_training_role_labels
from category_priors.joint_instance.streaming import StreamedScene
from category_priors.joint_instance.surface_supervision import SurfaceTargets,surface_loss,include_unobserved_objects
from category_priors.joint_instance.training import _calibrate_observations
from category_priors.joint_instance.types import RayBundle,SceneInput

ROOT=Path('/mnt/data/3dgs-research/outputs/scannetpp-pilot-20261017')
OUT=ROOT/'learning/train'
SCENES=('00777c41d4','00a231a370')


def write(path,value):
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(path)


def record(kind,**kwargs):
    value=dict(kind=kind,at=time.time(),**kwargs)
    with (OUT/'history.jsonl').open('a') as stream:
        stream.write(json.dumps(value)+'\n')
    print(json.dumps(value),flush=True)


def checkpoint(model,optimizer,step,sequence):
    value=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,
        model_config=asdict(model.config),sequence=sequence,torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all(),training_physical_scenes=list(SCENES),
        supervision='set-valued native physical surface projections; GT never enters inference',
        task='small two-scene learning validation, not a category contribution or held-out result')
    temporary=OUT/'checkpoint.pt.partial'
    torch.save(value,temporary)
    temporary.replace(OUT/'checkpoint.pt')
    if step in (0,50,100,150,200):
        torch.save(value,OUT/f'checkpoint-{step:04}.pt')


def load_contributions(sid):
    with np.load(ROOT/'learning/surface-targets-grid'/sid/'contributions.npz') as d:
        return RayBundle(**{k:torch.from_numpy(d[k].copy()) for k in RayBundle.__dataclass_fields__})


def role_labels(scene,sid):
    target=SurfaceTargets.load(ROOT/'learning/surface-targets'/(sid+'.npz'))
    n=scene.rays.num_rays
    indices=torch.arange(n)
    # Annotation-derived masks on their own image domain, solely for loss/calibration.
    virtual=SceneInput(sid,sid,torch.zeros(n,3),torch.empty(n,0),
        RayBundle(indices,indices,torch.ones(n),torch.zeros(n),scene.rays.view_index),scene.observations)
    return infer_training_role_labels(virtual,target.strict())


def one_step(model,optimizer,runner,rays,targets,labels):
    optimizer.zero_grad(set_to_none=True)
    result=runner.forward()
    mass=runner.project(result,rays)
    roles=model.observation_model.role_supervision_loss(runner.scene,labels)
    losses=surface_loss(result,mass,targets,role_loss=roles)
    if not all(torch.isfinite(v).all() for v in losses.values()):
        raise FloatingPointError('Nonfinite surface objective before update')
    losses['total'].backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return {k:float(v.detach()) for k,v in losses.items()},float(norm)


@torch.no_grad()
def diagnostic(model,runner,rays,targets,sid,step):
    model.eval()
    result=runner.forward()
    mass=runner.project(result,rays)
    existence=result.existence_logits.sigmoid()
    confidence,classes=result.class_logits.softmax(-1).max(-1)
    scores=existence*confidence
    ids=mass.argmax(-1)
    unresolved=rays.residual.to(mass)>mass.max(-1).values
    foreground=ids>0
    ids[unresolved | (foreground & (existence[(ids-1).clamp_min(0)]<.5))]=0
    prediction=FrozenPredictions(ids,classes,scores,sid,sid)
    destination=OUT/f'diagnostics/{step:04}/{sid}'
    destination.mkdir(parents=True,exist_ok=True)
    save_frozen_predictions(prediction,destination/'surface-predictions.npz')
    surface=include_unobserved_objects(evaluate_predictions(prediction,targets.strict(),iou_thresholds=(.5,)),targets)
    surface.update(protocol='training_views_surface_samples_not_heldout_or_official_AP',
        unresolved_ray_count=int(unresolved.sum()),surface_omission=1-surface['foreground_recall'] if surface['foreground_recall'] is not None else None)
    # Export all original Gaussian memberships, even outside any supervised ray.
    pieces=[]
    for assignment,_ in runner.assignment_chunks(result):
        hard=assignment.argmax(-1)
        foreground=hard>0
        hard[foreground & (existence[(hard-1).clamp_min(0)]<.5)]=0
        pieces.append(hard.cpu())
    full=FrozenPredictions(torch.cat(pieces),classes,scores,sid,sid)
    save_frozen_predictions(full,destination/'gaussian-predictions.npz')
    original=load_targets(ROOT/'targets'/(sid+'.npz'))
    centers=include_unobserved_objects(evaluate_predictions(full,original,iou_thresholds=(.5,)),original)
    centers['protocol']='diagnostic_agreement_with_existing_5cm_center_correspondence_known_unreliable_not_surface_accuracy'
    write(destination/'metrics.json',dict(step=step,scene_id=sid,surface=surface,center_correspondence=centers))
    record('diagnostic',step=step,scene_id=sid,objects=surface['gt_instances'],
        observed_objects=surface['observed_gt_instances'],surface_iou=surface['mean_matched_iou'],
        missed_or_unsupported=surface['thresholds']['0.5']['false_negative'],
        no_surface_samples=len(surface['objects_without_unambiguous_surface_samples']),
        surface_omission=surface['surface_omission'],merges=surface['merged_prediction_count'])
    model.train()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--probe-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(8*1024**3/torch.cuda.get_device_properties(0).total_memory)
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'checkpoint.pt').exists() and not args.resume:
        raise FileExistsError('Preserve existing checkpoint; use diagnosed resume')
    if any(not (ROOT/'learning/capacity'/(s+'.json')).exists() for s in SCENES):
        raise RuntimeError('Both complete original-geometry capacity probes must finish first')
    write(OUT/'protocol.json',dict(scenes=list(SCENES),official_training_only=True,steps=200,
        updates_per_scene=100,seed=0,initialization='fresh seed-0 model, all 142 queries/classes initialized together',
        slots=142,regions=4,hidden_dim=32,iterations=2,learning_rate=3e-4,structure_mode='generic',
        automatic_observations='Original 8 RGB views, frozen full-image DINO and SAM; unchanged four-role inference',
        supervision='38400 fixed uniform image-grid rays per scene; native Talpha projected label-set likelihood and singleton Dice, positive observed existence, known class CE and training role labels',
        absent_surface_objects='Retained in complete 142/53 annotation denominators; no absence loss from unsupported views',
        deliberate_objective_change='Unreliable nearest-center membership, geometric counterexample and region compactness objectives are not used in this surface-supervision validation',
        comparison='Before/after small learning validation only; not evidence of category benefit or novel-scene generalization',
        diagnostics=[0,50,100,150,200],geometry_and_original_targets_preserved=True,view_dropout=0,ray_dropout=0,
        probes_excluded_from_learning=True,memory_budget_bytes=8*1024**3,no_elapsed_time_limit=True))
    record('loading_inputs')
    scenes={s:load_scene(ROOT/'inputs-full-image'/(s+'.npz')) for s in SCENES}
    model=JointInstanceModel(JointInstanceConfig(input_dim=scenes[SCENES[0]].features.shape[1],
        num_classes=84,num_objects=142,num_regions=4,hidden_dim=32,iterations=2,
        point_chunk_size=8192,structure_mode='generic'),ObservationRoleModel()).cuda()
    targets={s:SurfaceTargets.load(ROOT/'learning/surface-targets-grid'/(s+'.npz'),'cuda') for s in SCENES}
    labels={s:role_labels(scenes[s],s) for s in SCENES}
    counts=torch.zeros(84,device='cuda')
    for target in targets.values():
        known=target.instance_classes[target.instance_classes>=0]
        counts+=torch.bincount(known,minlength=84)
    model.set_class_prior(counts)
    sequence=[]
    generator=torch.Generator().manual_seed(0)
    for _ in range(100):
        sequence.extend([SCENES[i] for i in torch.randperm(2,generator=generator).tolist()])
    step=0
    if not args.resume:
        empty=torch.empty(0,dtype=torch.long);empty_float=torch.empty(0)
        calibration=[(replace(scenes[s],xyz=torch.empty(0,3),features=torch.empty(0,392),
            rays=RayBundle(empty,empty,empty_float,empty_float,empty),ray_features=None),labels[s]) for s in SCENES]
        _calibrate_observations(model.observation_model,calibration,50,'cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    if args.resume:
        saved=torch.load(OUT/'checkpoint.pt',map_location='cuda',weights_only=False)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);step=saved['step']
        sequence=saved['sequence'];torch.set_rng_state(saved['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);del saved
    else:
        checkpoint(model,optimizer,0,sequence)
    runners={s:StreamedScene(model,scenes[s]) for s in SCENES}
    rays={s:load_contributions(s) for s in SCENES}
    labels={s:{k:v.cuda() for k,v in labels[s].items()} for s in SCENES}
    if not (OUT/'objective-capacity.json').exists():
        results=[]
        for sid in SCENES:
            torch.cuda.reset_peak_memory_stats();started=time.monotonic()
            record('objective_capacity_probe',scene_id=sid)
            values,norm=one_step(model,optimizer,runners[sid],rays[sid],targets[sid],labels[sid])
            torch.cuda.synchronize()
            results.append(dict(scene_id=sid,seconds=time.monotonic()-started,gradient_norm=norm,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),losses=values,formal_steps=0))
            # Each test uses the same preserved initial checkpoint/optimizer/RNG.
            saved=torch.load(OUT/'checkpoint.pt',map_location='cuda',weights_only=False)
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
            del saved
        write(OUT/'objective-capacity.json',dict(probes=results,probe_updates_discarded=True))
    if args.probe_only:
        record('objective_capacity_complete',learning_steps=step);return
    if step==0:
        for sid in SCENES:
            diagnostic(model,runners[sid],rays[sid],targets[sid],sid,0)
    for step in range(step+1,201):
        sid=sequence[step-1]
        torch.cuda.reset_peak_memory_stats();started=time.monotonic()
        values,norm=one_step(model,optimizer,runners[sid],rays[sid],targets[sid],labels[sid])
        checkpoint(model,optimizer,step,sequence)
        record('training',step=step,scene_id=sid,seconds=time.monotonic()-started,gradient_norm=norm,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),**values)
        if step in (50,100,150,200):
            for scene_id in SCENES:
                diagnostic(model,runners[scene_id],rays[scene_id],targets[scene_id],scene_id,step)
    record('learning_complete',steps=200,per_scene_updates=100)
    write(OUT/'complete.json',dict(steps=200,per_scene_updates=100,completed_at=time.time(),report_pending=True))


if __name__=='__main__':
    main()
