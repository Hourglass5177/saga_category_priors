"""Budgeted visibility, paired SAM/alpha observations, and final classification."""
import argparse
from dataclasses import asdict
import hashlib
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

from matrix import OUT,ROOT,SOURCE,PairedRuntime,contexts
from run_effective_repair import read,save,slug,Runtime,BASE,VERSION
from category_priors.category_scale import resolve_prior
from category_priors.multiview_repair import metric_crop,boundary_reasons
from category_priors.object_verification.model_adapter import CropTransform


class ModelRuntime(PairedRuntime):
    def scene(self,sid):
        if getattr(self,'sid',None)==sid:return
        if hasattr(self,'renderer'):del self.renderer
        super().scene(sid)
        from category_priors.object_verification.frozen_scene import NativeMeasurementRenderer
        self.renderer=NativeMeasurementRenderer(self.assets)

    def classify(self,view,mask):
        try:return super().classify(view,mask)
        except RuntimeError as e:
            if not str(e).startswith('Uncached classification requires'):raise
        return Runtime.classify(self,view,mask)


def runtime(stage):
    rt=ModelRuntime(OUT/'R1/global');rt.out=OUT/'model-cache'
    rt.out.mkdir(exist_ok=True)
    import torch
    rt.torch=torch
    if stage in ('observe','classify'):
        from category_priors.object_scope.alpha_clip_model import load_local_alpha_clip
        rt.alpha=load_local_alpha_clip(read(rt.plan['alpha_spec']),device='cuda')
        with torch.inference_mode():
            tokens=rt.alpha.tokenize(['a photo of a '+c+'.' for c in rt.plan['classes32']]).to('cuda')
            rt.text_features=rt.alpha.model.encode_text(tokens).float().cpu().numpy()
    if stage=='observe':
        from category_priors.object_scope.native_models import load_sam
        rt.predictor=load_sam(read(rt.plan['sam_spec']),device='cuda').predictor
    return rt


def visibility():
    rt=runtime('visibility');done=[]
    for r in read(OUT/'query-preparation.json')['requests']:
        rt.scene(r['sid'])
        for view in (r['generation'],r['validation']):
            rt.data(view);done.append(view)
        save(OUT/'visibility-progress.json',dict(views=sorted(set(done)),complete=False))
        print('VISIBILITY',r['uid'],flush=True)
    save(OUT/'visibility-progress.json',dict(views=sorted(set(done)),complete=True))


def observe():
    rt=runtime('observe');requests=read(OUT/'verification-requests.json')['requests'];done=[];calls=0;reused=0
    for r in requests:
        receipt=OUT/'answers'/r['id']/'result.json'
        if receipt.exists():raise ValueError('Completed physical source must not be rerun')
        rt.scene(r['sid']);result=dict(uid=r['uid'],sid=r['sid'],views=[r['generation'],r['validation']],
            generation={},validation=[],priors={},inputs=[],complete=False)
        for role,view in [('generation',r['generation']),('validation',r['validation'])]:
            data=rt.data(view);cam=rt.cameras[view];i=0 if role=='generation' else 1
            if role=='validation':
                # A common full photograph is independent of either size prior.
                crops={'shared':CropTransform(data['ids'].shape,0,0,cam.width,cam.height)}
            else:crops={}
            modes=('category','global') if role=='generation' else ('shared',)
            for mode in modes:
                paths=[]
                for endpoint,xy,member in [('a',r['a_xy'][i],r['a_id']),('b',r['b_xy'][i],r['b_id'])]:
                    if role=='generation':
                        prior=resolve_prior(rt.scale_priors,r['hypothesis'],mode)
                        prior.update(quantile='q50',diagonal_m=prior['sizes_m']['q50'])
                        depth=float(cam.optical_z_m(rt.assets.xyz_scene[[member]])[0])
                        crop,location=metric_crop(data['ids'].shape,np.asarray([xy]),math.sqrt(cam.fx*cam.fy),prior['diagonal_m'],depth)
                        result['priors'][mode]=prior
                    else:crop=crops['shared'];prior=None;location=None
                    payload=dict(camera=view,crop={k:v for k,v in asdict(crop).items() if k!='requested_side'},point=xy)
                    key=hashlib.sha256(__import__('json').dumps(payload,sort_keys=True).encode()).hexdigest()
                    folder=OUT/'model-inputs'/r['sid']/key;cache=folder/'complete.json'
                    if cache.exists():
                        adopted=read(cache)['paths'];reused+=1
                    else:
                        rgb,valid=crop.extract(data['rgb'])
                        folder.mkdir(parents=True,exist_ok=True)
                        save(folder/'model-call.json',dict(status='started',input=payload,model='SAM',physical_source=r['uid']))
                        with rt.torch.inference_mode():
                            rt.predictor.set_image(rgb)
                            masks,qualities,_=rt.predictor.predict(point_coords=crop.image_to_crop_points(np.asarray([xy],float)),
                                point_labels=np.ones(1,np.int64),multimask_output=True)
                        calls+=1
                        save(folder/'model-call.json',dict(status='model_returned',input=payload,model='SAM',physical_source=r['uid']))
                        actual=dict(crop=asdict(crop),positive_points_image=[xy],prior=prior,location=location,
                            observation_role=role,physical_source=r['uid'],endpoint=endpoint)
                        full=[crop.mask_to_image(m) for m in masks]
                        adopted=rt.adopt_raw(view,full,crop,folder,actual_input=actual,qualities=qualities,
                            source='paired-object-v2-'+role,interpretation_observation=True)
                        for path in adopted:
                            row=read(Path(path)/'observation.json')
                            with np.load(Path(path)/'prediction.npz') as z:mask=z['sam'].copy();observed=z['actual_observed_pixels'].copy()
                            row['semantics']=rt.classify(view,mask);row['observation_role']=role
                            row['boundaries']=boundary_reasons(mask,observed);save(Path(path)/'observation.json',row)
                        save(cache,dict(paths=adopted,input=payload,model_calls=1))
                    paths.extend(adopted)
                    result['inputs'].append(dict(mode=mode,role=role,endpoint=endpoint,key=key,crop=asdict(crop),
                        prior=prior,location=location,point=xy,paths=adopted))
                if role=='generation':result['generation'][mode]=sorted(set(paths))
                else:result['validation']=sorted(set(paths))
        result['complete']=True;save(receipt,result);done.append(r['uid'])
        save(OUT/'observation-progress.json',dict(complete=False,sources=done,sam_calls=calls,reused_inputs=reused))
        print('PAIRED OBSERVATION',r['uid'],'SAM calls',calls,flush=True)
    save(OUT/'observation-progress.json',dict(complete=True,sources=done,sam_calls=calls,reused_inputs=reused))


def classify():
    from category_priors.common_geometry_selector import semantic_state
    from category_priors.prediction_contract import normalize_prediction
    rt=runtime('classify');completed=[]
    for condition in ('R0','R1','R2','R3'):
        for mode in ('category','global'):
            root=OUT/condition/mode
            if not (root/'predictions-complete.json').exists():raise ValueError('Predictions must be frozen before classification')
            plan=read(root/'plan.json');rt.plan['observation_roles']=plan.get('observation_roles',{})
            bank_paths=list(root.glob('local/*/bank.json'))+list(root.glob('tail-cache-replay/*/banks/*/bank.json'))
            bank_paths+=list(root.glob('local/*/expanded/bank.json'))+list(root.glob('tail-cache-replay/*/banks/*/expanded/bank.json'))
            bank_by_uid={}
            for file in bank_paths:
                bank=read(file);sid=bank['uid'].split(':')[0];rt.scene(sid)
                row=next(r for r in bank['candidates'] if r['id']==bank['selected_id'])
                with np.load(row['members_file']) as z:members=z['members'].copy()
                row['semantics']=rt.classify_members(members,bank['views']);save(file,bank)
                bank_by_uid[bank['uid']]=bank
            for file in sorted(list(root.glob('local-scenes/*/scene.json'))+list(root.glob('tail-scenes/*/scene.json'))):
                scene=read(file);sid=file.parent.name.rsplit('-',1)[0];rt.scene(sid);labels=np.asarray(scene['point_labels'])
                for k,meta in scene['instances'].items():
                    if meta.get('classification_status')!='pending_model':continue
                    uid=meta['object_uid'].split('#')[0];bank=bank_by_uid.get(uid)
                    if bank is None and uid.startswith('B0:'):
                        bank=next((b for u,b in bank_by_uid.items() if u.startswith(sid+':B0:') and int(u.rsplit(':',1)[1])==int(uid.split(':')[1])),None)
                    views=meta.get('semantic_views') or (bank['views'] if bank else [])
                    if not views:raise ValueError('Missing classification views for '+uid)
                    sem=rt.classify_members(np.flatnonzero(labels==int(k)),views)
                    label,status=semantic_state(sem,rt.assets.saga20)
                    meta.update(**{'class':label,'semantics':sem,'classification_status':status})
                scene['classification_complete']=not any(m.get('classification_status')=='pending_model' for m in scene['instances'].values())
                save(file,scene,compact=True)
                allowed={k:v for k,v in scene['instances'].items() if v['class'] in rt.assets.saga20}
                exported=normalize_prediction(labels,allowed)
                save(file.with_name('scene-evaluation.json'),dict(point_labels=exported.point_labels.tolist(),instances=exported.instances,geometry_source=str(file)),compact=True)
            completed.append(condition+'/'+mode);save(OUT/'classification-progress.json',dict(complete=False,conditions=completed))
            print('CLASSIFIED',condition,mode,flush=True)
    save(OUT/'classification-progress.json',dict(complete=True,conditions=completed,semantic_calls=rt.stats['semantic_count']))


def controller(stage,label):
    from category_priors.object_verification.study import StudyLedger
    from category_priors.object_verification.supervisor import run_supervised_task
    if stage=='classify':
        from report import freeze_predictions
        audit=read(OUT/'actual-answer-equivalence.json')
        expected=4*sum(bool(r.get('paths')) for r in read(OUT/'feedback-manifest.json')['contexts'].values())
        if not audit['all_match'] or len(audit['rows'])!=expected:raise ValueError('Actual answer replay incomplete')
        freeze_predictions()
    decision_file=OUT/('query-preparation.json' if stage=='visibility' else 'verification-requests.json')
    decision_sha=hashlib.sha256(decision_file.read_bytes()).hexdigest()
    ledger=StudyLedger(ROOT.parent/'study-ledger.jsonl',VERSION);state=ledger.status()
    if state['active']:raise ValueError('An existing ledger lease is active')
    phase=[a for a in state['attempts'] if a['task_id'].startswith('category-scale-')]
    current=[a for a in phase if '-multiview-' in a['task_id']]
    spent=lambda rows:sum(a.get('occupied_gpu_seconds',0.) for a in rows)
    shared=[a for a in phase if 'shared-regional-verification' in a['task_id'] or 'decision-query-verification' in a['task_id']]
    remaining=min(1080-spent(shared),state['remaining_gpu_seconds'],18*3600-spent(phase),11.2*3600-spent(current),
        8*3600-spent([a for a in phase if a['task_id'].startswith('category-scale-E1-')]),
        5*3600-spent([a for a in current if '-multiview-E1-' in a['task_id']]))
    allocation=OUT/'gpu-allocation.json'
    if not allocation.exists():save(allocation,dict(initial_remaining=remaining,exit_reserve=10,
        observation_cap=int(.8*max(0,remaining-10)),classification_reserve=max(0,remaining-10)-int(.8*max(0,remaining-10))))
    alloc=read(allocation)
    ours=[a for a in shared if 'object-v2-20261013' in a['task_id']]
    cap=min(remaining-10,alloc['observation_cap']-spent(ours)) if stage!='classify' else remaining-10
    cap=int(cap)
    if cap<10:raise ValueError('Budget exhausted before '+stage)
    task='category-scale-E1-multiview-E1-decision-query-verification-object-v2-20261013-'+stage+'-'+label
    argv=[sys.executable,str(Path(__file__).with_name('launch.py')),'supervised.py',stage,'--worker']
    env=dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
        PYTHONPATH=os.environ['PYTHONPATH'],PYTHONUNBUFFERED='1')
    job=OUT/'jobs'/(stage+'-'+label)
    result=run_supervised_task(ledger,task,spec=dict(experiment_version=VERSION,kind='gpu',argv=argv,cwd=str(OUT),
        env=env,cap_seconds=cap,purpose='approved paired object-explanation-v2 '+stage),
        argv=argv,cwd=OUT,attempt_dir=job,env=env,poll_seconds=1,
        gate_validator=lambda _:{'authorization':'User approved paired fixed cohort, original shared E1 cap',
                                  'frozen_inputs_sha256':hashlib.sha256((OUT/'frozen-inputs.json').read_bytes()).hexdigest(),
                                  'frozen_content_sha256':hashlib.sha256((OUT/'frozen-content.json').read_bytes()).hexdigest(),
                                  'decisions_sha256':decision_sha})
    save(job/'result.json',result)
    print({k:result.get(k) for k in ('task_id','status','process_complete','returncode','reason','receipt')},flush=True)
    raise SystemExit(0 if result['process_complete'] else 1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['visibility','observe','classify'])
    p.add_argument('--worker',action='store_true');p.add_argument('--label',default='01');a=p.parse_args()
    if a.worker:globals()[a.stage]()
    else:controller(a.stage,a.label)
